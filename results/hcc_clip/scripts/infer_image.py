#!/usr/bin/env python
"""Nhập đường dẫn ảnh -> trả về category, object và caption tiếng Việt.

Chạy từ thư mục gốc project (thư mục chứa hcc/ và scripts/):

  # 1 hoặc nhiều ảnh
  python scripts/infer_image.py --ckpt runs/C/best.pt anh1.jpg anh2.jpg

  # chế độ nhập tay: gõ đường dẫn ảnh rồi Enter, bỏ trống để thoát
  python scripts/infer_image.py --ckpt runs/C/best.pt

  # chọn loại caption: combined (mặc định), visual, composition, attribute, cultural, historical, all
  python scripts/infer_image.py --ckpt runs/C/best.pt anh.jpg --caption-types combined,historical

Dùng như thư viện:
  from scripts.infer_image import HCCPredictor
  p = HCCPredictor("runs/C/best.pt")
  p.predict("anh.jpg")  # -> dict(category, object, caption, ...)

Ghi chú:
  * Caption luôn dùng nhãn DỰ ĐOÁN (cond_source="pred"), tức điều kiện triển khai thực tế.
  * tokenizer.model được tìm trong cùng thư mục với checkpoint (train_stage2.py tự copy vào đó).
  * Checkpoint giai đoạn 1 chỉ cho category/object, không có caption.
"""
import argparse
import sys
from pathlib import Path

import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from hcc.cli_utils import configure_utf8_stdio  # noqa: E402
from hcc.data.captions import CAPTION_TYPES  # noqa: E402

configure_utf8_stdio()
from hcc.data.dataset import build_transform  # noqa: E402
from hcc.data.tokenizer import CaptionTokenizer  # noqa: E402
from hcc.engine import get_device  # noqa: E402
from hcc.models.hcc_model import load_model  # noqa: E402


class HCCPredictor:
    def __init__(self, ckpt, tokenizer=None, device="auto", decode="joint", topk=3):
        self.device = get_device(device)
        self.decode, self.topk = decode, topk
        self.model, _ = load_model(ckpt, self.device)
        self.tax = self.model.taxonomy
        self.tf = build_transform(self.model.backbone.image_size, train=False)
        self.tokenizer, self.specials = None, ()
        if self.model.decoder is not None:
            tok = Path(tokenizer) if tokenizer else Path(ckpt).parent / "tokenizer.model"
            if not tok.exists():
                raise FileNotFoundError(f"Không thấy {tok}. Truyền --tokenizer <đường dẫn tokenizer.model>.")
            self.tokenizer = CaptionTokenizer(tok)
            self.specials = tuple([self.tokenizer.unk_id, self.tokenizer.bos_id,
                                   *self.tokenizer.type_ids.values()])

    @torch.no_grad()
    def predict(self, image_path, caption_types=("combined",), **gen_kwargs):
        tax = self.tax
        x = self.tf(Image.open(image_path).convert("RGB")).unsqueeze(0).to(self.device)
        _, cl, ol = self.model.features(x)
        dec = self.model.classifier.decode(cl, ol, self.decode)
        cat_id, obj_id = int(dec["cat"][0]), int(dec["obj"][0])
        cat_p, obj_p = dec["cat_logp"][0].exp(), dec["joint_logp"][0].exp()
        ok = obj_p.topk(min(self.topk, tax.n_obj))
        res = {
            "image": str(image_path),
            "category": tax.cat_label(cat_id),
            "category_prob": round(float(cat_p[cat_id]), 4),
            "object": tax.obj_label(obj_id),
            "object_prob": round(float(obj_p[obj_id]), 4),
            "top_objects": [(tax.obj_label(int(i)), round(float(p), 4)) for p, i in zip(ok.values, ok.indices)],
        }
        if self.tokenizer is not None:
            kw = dict(max_new_tokens=191, min_new_tokens=8, no_repeat_ngram=3, repetition_penalty=1.0,
                      temperature=0.0, top_p=1.0)
            kw.update(gen_kwargs)
            caps = {}
            for t in caption_types:
                out = self.model.generate(
                    x, torch.tensor([self.tokenizer.type_token_id(t)], device=self.device),
                    cond_source="pred", decode=self.decode, eos_id=self.tokenizer.eos_id,
                    ban_ids=self.specials, **kw)
                caps[t] = self.tokenizer.decode(out["ids"][0])
            res["captions"] = caps
        return res


def show(r):
    print(f"\nẢnh      : {r['image']}")
    print(f"Category : {r['category']}  ({r['category_prob']:.2f})")
    print(f"Object   : {r['object']}  ({r['object_prob']:.2f})")
    print("Top object: " + "; ".join(f"{n} {p:.2f}" for n, p in r["top_objects"]))
    for t, c in r.get("captions", {}).items():
        print(f"Caption [{t}]: {c}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("images", nargs="*", help="đường dẫn ảnh; bỏ trống để nhập tay")
    default_ckpt = Path(__file__).resolve().parents[1] / "runs" / "best.pt"
    ap.add_argument("--ckpt", default=str(default_ckpt), help="checkpoint (mặc định: runs/best.pt)")
    ap.add_argument("--tokenizer", default=None)
    ap.add_argument("--caption-types", default="combined")
    ap.add_argument("--decode", default="joint", choices=["joint", "topdown", "flat"])
    ap.add_argument("--device", default="auto")
    args = ap.parse_args()

    types = CAPTION_TYPES if args.caption_types == "all" else args.caption_types.split(",")
    pred = HCCPredictor(args.ckpt, args.tokenizer, args.device, args.decode)

    if args.images:
        for p in args.images:
            show(pred.predict(p, types))
        return
    while True:
        p = input("\nĐường dẫn ảnh (Enter để thoát): ").strip().strip('"').strip("'")
        if not p:
            break
        try:
            show(pred.predict(p, types))
        except Exception as e:  # noqa: BLE001
            print("Lỗi:", e, file=sys.stderr)


if __name__ == "__main__":
    main()
