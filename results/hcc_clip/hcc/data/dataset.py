"""Dataset + collate cho 2 giai đoạn.

Bản ghi đã xử lý (jsonl, do scripts/prepare_data.py tạo):
  {"uid", "image_path", "cat", "obj", "cat_id", "obj_id", "captions": {loại: văn bản}}

Giai đoạn 2 giữ NGUYÊN 6 caption riêng biệt: mỗi lần lấy mẫu một loại caption cho ảnh (có trọng số,
ưu tiên `combined`), kèm token điều khiển loại caption. Khi đánh giá dùng `fixed_type` để cố định loại.
"""
from __future__ import annotations

import random
from pathlib import Path

import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset

from hcc.data.captions import CAPTION_TYPES
from hcc.data.records import resolve_image_path

CLIP_MEAN = (0.48145466, 0.4578275, 0.40821073)
CLIP_STD = (0.26862954, 0.26130258, 0.27577711)

DEFAULT_TYPE_WEIGHTS = {"combined": 0.40, "visual": 0.12, "composition": 0.12,
                        "attribute": 0.12, "cultural": 0.12, "historical": 0.12}


def build_transform(size: int, train: bool, flip: bool = True, crop_scale: tuple = (0.6, 1.0)):
    import torchvision.transforms as T
    from torchvision.transforms import InterpolationMode

    norm = T.Normalize(CLIP_MEAN, CLIP_STD)
    if train:
        ops = [T.RandomResizedCrop(size, scale=crop_scale, interpolation=InterpolationMode.BICUBIC)]
        if flip:
            ops.append(T.RandomHorizontalFlip())
        return T.Compose(ops + [T.ToTensor(), norm])
    return T.Compose([T.Resize(size, interpolation=InterpolationMode.BICUBIC), T.CenterCrop(size),
                      T.ToTensor(), norm])


class HCCDataset(Dataset):
    def __init__(self, records: list[dict], image_root: str | Path, image_size: int = 224,
                 mode: str = "stage1", train: bool = False, tokenizer=None, max_len: int = 192,
                 fixed_type: str | None = None, type_weights: dict | None = None,
                 flip: bool = True, crop_scale: tuple = (0.6, 1.0)):
        assert mode in ("stage1", "stage2")
        if mode == "stage2" and tokenizer is None:
            raise ValueError("stage2 cần tokenizer")
        if fixed_type is not None:
            records = [r for r in records if fixed_type in r.get("captions", {})]
        if mode == "stage2":
            records = [r for r in records if r.get("captions")]
        self.records, self.image_root, self.mode, self.train = records, Path(image_root), mode, train
        self.tok, self.max_len, self.fixed_type = tokenizer, max_len, fixed_type
        self.type_weights = type_weights or DEFAULT_TYPE_WEIGHTS
        self.tf = build_transform(image_size, train, flip, crop_scale)

    def __len__(self) -> int:
        return len(self.records)

    def _load_image(self, rec: dict):
        p = resolve_image_path(self.image_root, rec["image_path"])
        if p is None:
            raise FileNotFoundError(f"Không thấy ảnh: {rec['image_path']} (root={self.image_root})")
        with Image.open(p) as im:
            return self.tf(im.convert("RGB"))

    def _pick_type(self, rec: dict) -> str:
        caps = rec["captions"]
        if self.fixed_type is not None:
            return self.fixed_type
        if not self.train:
            return "combined" if "combined" in caps else next(iter(caps))
        avail = [t for t in CAPTION_TYPES if t in caps]
        w = [self.type_weights.get(t, 0.1) for t in avail]
        return random.choices(avail, weights=w, k=1)[0]

    def __getitem__(self, i: int) -> dict:
        rec = self.records[i]
        item = {"image": self._load_image(rec), "cat": rec["cat_id"], "obj": rec["obj_id"], "idx": i}
        if self.mode == "stage2":
            t = self._pick_type(rec)
            ids = self.tok.encode(rec["captions"][t], max_len=self.max_len, add_eos=True)
            item["tokens_in"] = [self.tok.type_token_id(t)] + ids[:-1]
            item["targets"] = ids
            item["ctype"] = CAPTION_TYPES.index(t)
        return item


def make_collate(pad_id: int = 0):
    def collate(batch: list[dict]) -> dict:
        out = {
            "image": torch.stack([b["image"] for b in batch]),
            "cat": torch.tensor([b["cat"] for b in batch], dtype=torch.long),
            "obj": torch.tensor([b["obj"] for b in batch], dtype=torch.long),
            "idx": torch.tensor([b["idx"] for b in batch], dtype=torch.long),
        }
        if "tokens_in" in batch[0]:
            L = max(len(b["targets"]) for b in batch)
            tin = torch.full((len(batch), L), pad_id, dtype=torch.long)
            tgt = torch.full((len(batch), L), pad_id, dtype=torch.long)
            for k, b in enumerate(batch):
                n = len(b["targets"])
                tin[k, :n] = torch.tensor(b["tokens_in"])
                tgt[k, :n] = torch.tensor(b["targets"])
            out["tokens_in"], out["targets"] = tin, tgt
            out["ctype"] = torch.tensor([b["ctype"] for b in batch], dtype=torch.long)
        return out
    return collate


def make_loader(ds: Dataset, batch_size: int, shuffle: bool, num_workers: int = 2, pad_id: int = 0,
                drop_last: bool = False) -> DataLoader:
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle, num_workers=num_workers,
                      collate_fn=make_collate(pad_id), pin_memory=torch.cuda.is_available(),
                      drop_last=drop_last, persistent_workers=num_workers > 0)
