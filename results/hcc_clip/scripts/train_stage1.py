#!/usr/bin/env python
"""Giai đoạn 1: huấn luyện Level 1 (Cultural Category) + Level 2 (Cultural Object) trên CLIP.

  L_stage1 = L_category + lambda * L_object

Chiến lược mặc định (xem DESIGN.md mục 5):
  * dùng CHUNG một CLIP Image Encoder cho cả hai head (multi-task);
  * Linear-probe 2 epoch đầu (chỉ train head) rồi mở 4 khối CLIP cuối với LR giảm dần theo độ sâu
    (LP-FT: giảm méo đặc trưng so với fine-tune ngay từ đầu);
  * label smoothing 0.1, AdamW + warmup + cosine, early stopping theo macro-F1 của Level 2.
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from hcc.cli_utils import add_common_args, configure_utf8_stdio, load_processed, tiny_clip_config  # noqa: E402

configure_utf8_stdio()
from hcc.data.dataset import HCCDataset, make_loader  # noqa: E402
from hcc.engine import get_device, train_stage1  # noqa: E402
from hcc.models.hcc_model import HCCModel, ModelConfig  # noqa: E402
from hcc.utils import Logger, seed_everything  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    add_common_args(ap)
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--lr-head", type=float, default=1e-3)
    ap.add_argument("--lr-enc", type=float, default=2e-5)
    ap.add_argument("--layer-decay", type=float, default=0.8)
    ap.add_argument("--wd-head", type=float, default=0.01)
    ap.add_argument("--wd-enc", type=float, default=0.05)
    ap.add_argument("--unfreeze-last-n", type=int, default=4, help="số khối CLIP cuối được fine-tune (0 = linear probe)")
    ap.add_argument("--lp-epochs", type=int, default=2, help="số epoch đầu chỉ train head")
    ap.add_argument("--warmup-epochs", type=float, default=1.0)
    ap.add_argument("--lam", type=float, default=1.0, help="hệ số lambda của L_object")
    ap.add_argument("--label-smoothing", type=float, default=0.1)
    ap.add_argument("--obj-mode", default="masked", choices=["masked", "flat"],
                    help="masked: CE chỉ trên các đối tượng cùng category (khuyến nghị)")
    ap.add_argument("--head-hidden", type=int, default=0)
    ap.add_argument("--head-dropout", type=float, default=0.1)
    ap.add_argument("--patience", type=int, default=4)
    ap.add_argument("--clip-grad", dest="grad_clip", type=float, default=1.0)
    args = ap.parse_args()

    seed_everything(args.seed)
    device = get_device(args.device)
    out = Path(args.out)
    log = Logger(out / "train_log.jsonl")
    tax, splits = load_processed(args.data)
    log(f"Taxonomy: {tax.n_cat} category, {tax.n_obj} đối tượng | "
        f"train={len(splits['train'])} val={len(splits['val'])} test={len(splits.get('test', []))} | device={device}")

    cfg = ModelConfig(clip_name_or_path=args.clip, local_files_only=args.local_files_only,
                      head_hidden=args.head_hidden, head_dropout=args.head_dropout)
    if args.tiny_clip:
        cfg.clip_config = tiny_clip_config()
    model = HCCModel(cfg, tax, pretrained_clip=not args.tiny_clip, with_decoder=False)
    size = model.backbone.image_size

    tr, va = splits["train"], splits["val"]
    if args.limit_train:
        tr, va = tr[: args.limit_train], va[: max(8, args.limit_train // 4)]
    train_ds = HCCDataset(tr, args.image_root, size, "stage1", train=True, flip=True)
    val_ds = HCCDataset(va, args.image_root, size, "stage1", train=False)
    train_loader = make_loader(train_ds, args.batch_size, True, args.num_workers)
    val_loader = make_loader(val_ds, args.batch_size, False, args.num_workers)

    targs = vars(args).copy()
    train_stage1(model, train_loader, val_loader, targs, out, device, log)
    log(f"Hoàn tất. Checkpoint tốt nhất: {out / 'best.pt'}")


if __name__ == "__main__":
    main()
