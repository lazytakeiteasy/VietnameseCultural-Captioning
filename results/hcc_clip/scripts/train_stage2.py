#!/usr/bin/env python
"""Giai đoạn 2: Classification-guided Image Captioning.

  L_stage2 = L_caption + alpha * L_aux ,   L_aux = L_cat + lambda * L_obj

Thí nghiệm đối chứng (chọn bằng --exp):
  A  CLIP + Decoder, KHÔNG điều kiện nhãn            (encoder + head đóng băng)
  B  + điều kiện Level 1                             (đóng băng)
  C  + điều kiện Level 1 và Level 2                  (đóng băng)
  D  + Level 1/2 + loss phụ trợ (alpha=0.5), mở 2 khối CLIP cuối + heads với LR nhỏ
  E  như D nhưng alpha=0 (tách riêng tác động của loss phụ trợ khỏi tác động của việc mở encoder)
"""
import argparse
import shutil
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from hcc.cli_utils import add_common_args, configure_utf8_stdio, load_processed  # noqa: E402

configure_utf8_stdio()
from hcc.data.dataset import HCCDataset, make_loader  # noqa: E402
from hcc.data.tokenizer import CaptionTokenizer  # noqa: E402
from hcc.engine import EXPERIMENTS, get_device, train_stage2  # noqa: E402
from hcc.models.hcc_model import HCCModel, ModelConfig, load_stage1_into  # noqa: E402
from hcc.utils import Logger, seed_everything, write_json  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    add_common_args(ap)
    ap.add_argument("--stage1", required=True, help="checkpoint giai đoạn 1 (best.pt)")
    ap.add_argument("--exp", default="C", choices=sorted(EXPERIMENTS))
    ap.add_argument("--tokenizer", default=None, help="mặc định <data>/tokenizer.model")
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--lr-dec", type=float, default=3e-4)
    ap.add_argument("--lr-enc", type=float, default=1e-5)
    ap.add_argument("--lr-head", type=float, default=1e-5)
    ap.add_argument("--layer-decay", type=float, default=0.8)
    ap.add_argument("--wd", type=float, default=0.01)
    ap.add_argument("--warmup-epochs", type=float, default=1.0)
    ap.add_argument("--lam", type=float, default=1.0)
    ap.add_argument("--alpha", type=float, default=None, help="ghi đè alpha của thí nghiệm")
    ap.add_argument("--unfreeze-last-n", type=int, default=None, help="ghi đè số khối CLIP mở")
    ap.add_argument("--cond-source", default="gt", choices=["gt", "pred", "mix"],
                    help="nhãn dùng làm điều kiện khi HUẤN LUYỆN")
    ap.add_argument("--decode", default="joint", choices=["joint", "topdown", "flat"])
    ap.add_argument("--p-pred", type=float, default=0.5)
    ap.add_argument("--noise-prob", type=float, default=0.1, help="xác suất thay nhãn điều kiện bằng nhãn sai")
    ap.add_argument("--null-prob", type=float, default=0.1, help="xác suất label dropout (token NULL)")
    ap.add_argument("--cls-label-smoothing", type=float, default=0.0)
    ap.add_argument("--cap-label-smoothing", type=float, default=0.1)
    ap.add_argument("--patience", type=int, default=5)
    ap.add_argument("--clip-grad", dest="grad_clip", type=float, default=1.0)
    ap.add_argument("--d-model", type=int, default=512)
    ap.add_argument("--n-layers", type=int, default=4)
    ap.add_argument("--n-heads", type=int, default=8)
    ap.add_argument("--d-ff", type=int, default=2048)
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--max-len", type=int, default=192, help="độ dài tối đa (token) của caption, gồm cả <eos>")
    args = ap.parse_args()

    seed_everything(args.seed)
    device = get_device(args.device)
    out = Path(args.out)
    log = Logger(out / "train_log.jsonl")
    preset = dict(EXPERIMENTS[args.exp])
    if args.alpha is not None:
        preset["alpha"] = args.alpha
    if args.unfreeze_last_n is not None:
        preset["unfreeze_last_n"] = args.unfreeze_last_n

    tax, splits = load_processed(args.data)
    tok_path = args.tokenizer or str(Path(args.data) / "tokenizer.model")
    tokenizer = CaptionTokenizer(tok_path)
    out.mkdir(parents=True, exist_ok=True)
    shutil.copy(tok_path, out / "tokenizer.model")

    ck1 = torch.load(args.stage1, map_location="cpu", weights_only=False)
    cfg = ModelConfig.from_dict(ck1["model_config"])           # mang theo clip_config -> dựng offline
    cfg.local_files_only = args.local_files_only or cfg.local_files_only
    cfg.d_model, cfg.n_layers, cfg.n_heads, cfg.d_ff = args.d_model, args.n_layers, args.n_heads, args.d_ff
    cfg.dropout, cfg.max_len, cfg.vocab_size = args.dropout, args.max_len, tokenizer.vocab_size
    cfg.use_cat, cfg.use_obj = preset["use_cat"], preset["use_obj"]

    model = HCCModel(cfg, tax, pretrained_clip=False, with_decoder=True)
    load_stage1_into(model, args.stage1)
    size = model.backbone.image_size
    log(f"Thí nghiệm {args.exp}: {preset} | stage1 epoch={ck1.get('epoch')} metrics={ {k: round(v, 3) for k, v in ck1.get('metrics', {}).items() if k in ('cat_acc', 'obj_acc', 'obj_macro_f1')} }")

    tr, va = splits["train"], splits["val"]
    if args.limit_train:
        tr, va = tr[: args.limit_train], va[: max(8, args.limit_train // 4)]
    train_ds = HCCDataset(tr, args.image_root, size, "stage2", train=True, tokenizer=tokenizer,
                          max_len=cfg.max_len, flip=False, crop_scale=(0.8, 1.0))
    val_ds = HCCDataset(va, args.image_root, size, "stage2", train=False, tokenizer=tokenizer,
                        max_len=cfg.max_len, fixed_type="combined")
    train_loader = make_loader(train_ds, args.batch_size, True, args.num_workers)
    val_loader = make_loader(val_ds, args.batch_size, False, args.num_workers)

    targs = {**vars(args), **preset}
    write_json(targs, out / "exp_config.json")
    train_stage2(model, train_loader, val_loader, targs, out, device, log, pad_id=tokenizer.pad_id)
    log(f"Hoàn tất. Checkpoint tốt nhất: {out / 'best.pt'}")


if __name__ == "__main__":
    main()
