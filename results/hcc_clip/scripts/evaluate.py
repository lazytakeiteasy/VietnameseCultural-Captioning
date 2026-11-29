#!/usr/bin/env python
"""Đánh giá đủ 3 cấp.

  --stage 1 : Level 1 / Level 2  (Accuracy, Macro P/R/F1, top-5, confusion matrix, báo cáo theo lớp)
  --stage 2 : Level 3 captioning (BLEU-1..4, METEOR(exact), ROUGE-L, CIDEr-D, BERTScore tuỳ chọn)
              với nhãn điều kiện THẬT (gt) và nhãn DỰ ĐOÁN (pred) -> đo ảnh hưởng của sai số phân loại.

Ví dụ:
  python scripts/evaluate.py --stage 1 --ckpt runs/s1/best.pt --data data_processed --image-root ROOT --out runs/s1/eval
  python scripts/evaluate.py --stage 2 --ckpt runs/C/best.pt --data data_processed --image-root ROOT \
         --out runs/C/eval --cond-source both --caption-types combined,visual,cultural,historical
"""
import argparse
import csv
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from hcc.cli_utils import configure_utf8_stdio, load_processed  # noqa: E402

configure_utf8_stdio()
from hcc.data.captions import CAPTION_TYPES  # noqa: E402
from hcc.data.dataset import HCCDataset, make_loader  # noqa: E402
from hcc.data.tokenizer import CaptionTokenizer  # noqa: E402
from hcc.engine import Amp, evaluate_captioning, evaluate_stage1, get_device  # noqa: E402
from hcc.metrics.classification import confusion_matrix  # noqa: E402
from hcc.models.hcc_model import load_model  # noqa: E402
from hcc.utils import write_json, write_jsonl  # noqa: E402


def eval_stage1(args, model, tax, records, device):
    ds = HCCDataset(records, args.image_root, model.backbone.image_size, "stage1", train=False)
    loader = make_loader(ds, args.batch_size, False, args.num_workers)
    metrics, extra = evaluate_stage1(model, loader, device, Amp(args.amp, device))
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    write_json(metrics, out / f"stage1_{args.split}_metrics.json")
    write_json({"category": extra["cat_report"], "object": extra["obj_report"]}, out / f"stage1_{args.split}_per_class.json")
    cm = confusion_matrix(extra["arrays"]["gt_cat"], extra["arrays"]["cat_head"], tax.n_cat)
    with open(out / f"stage1_{args.split}_confusion_category.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["gt\\pred"] + tax.category_display)
        for i, row in enumerate(cm):
            w.writerow([tax.category_display[i]] + row.tolist())
    print("=== Level 1 / Level 2 ===")
    for k in ("n", "cat_acc", "cat_macro_precision", "cat_macro_recall", "cat_macro_f1", "obj_acc", "obj_macro_f1",
              "obj_top5", "obj_acc_topdown", "obj_acc_flat", "obj_acc_given_cat_correct", "flat_hierarchy_consistency"):
        print(f"  {k:30s} {metrics[k]:.4f}" if k != "n" else f"  {k:30s} {metrics[k]}")


def eval_stage2(args, model, tax, records, device):
    if model.decoder is None:
        sys.exit("Checkpoint này không có decoder (là checkpoint giai đoạn 1).")
    tokenizer = CaptionTokenizer(args.tokenizer or Path(args.ckpt).parent / "tokenizer.model")
    types = CAPTION_TYPES if args.caption_types == "all" else args.caption_types.split(",")
    sources = ["gt", "pred"] if args.cond_source == "both" else [args.cond_source]
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    amp = Amp(args.amp, device)
    gk = {"max_new_tokens": args.max_new_tokens, "no_repeat_ngram": args.no_repeat_ngram,
          "repetition_penalty": args.repetition_penalty}
    summary = {}
    for t in types:
        ds = HCCDataset(records, args.image_root, model.backbone.image_size, "stage2", train=False,
                        tokenizer=tokenizer, max_len=model.cfg.max_len, fixed_type=t)
        if args.max_samples:
            ds.records = ds.records[: args.max_samples]
        if len(ds) == 0:
            print(f"[!] không có mẫu loại '{t}', bỏ qua")
            continue
        loader = make_loader(ds, args.batch_size, False, args.num_workers, tokenizer.pad_id)
        for src in sources:
            res, rows = evaluate_captioning(model, loader, tokenizer, device, amp, cond_source=src,
                                            decode=args.decode, gen_kwargs=gk, use_bertscore=args.bertscore)
            res["caption_type"] = t
            write_json(res, out / f"eval_{args.split}_{src}_{t}.json")
            write_jsonl(rows, out / f"preds_{args.split}_{src}_{t}.jsonl")
            summary[f"{t}/{src}"] = res
            print(f"[{t:11s} | cond={src:4s} | n={res['n']}] BLEU-4={res['BLEU-4']:.4f} METEOR*={res['METEOR_exact']:.4f} "
                  f"ROUGE-L={res['ROUGE-L']:.4f} CIDEr-D={res['CIDEr-D']:.4f} obj_mention={res.get('object_name_mention_rate', 0):.3f} "
                  f"| cls cat/obj acc={res['cls_cat_acc']:.3f}/{res['cls_obj_acc']:.3f}")
    write_json(summary, out / f"eval_{args.split}_summary.json")
    if "combined/gt" in summary and "combined/pred" in summary:
        g, p = summary["combined/gt"], summary["combined/pred"]
        print("Ảnh hưởng của sai số phân loại (combined): "
              + ", ".join(f"Δ{k}={g[k] - p[k]:+.4f}" for k in ("BLEU-4", "ROUGE-L", "CIDEr-D")))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", type=int, required=True, choices=[1, 2])
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--image-root", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--split", default="test", choices=["val", "test"])
    ap.add_argument("--tokenizer", default=None)
    ap.add_argument("--cond-source", default="both", choices=["gt", "pred", "both"])
    ap.add_argument("--decode", default="joint", choices=["joint", "topdown", "flat"])
    ap.add_argument("--caption-types", default="combined", help="vd combined,visual hoặc all")
    ap.add_argument("--max-samples", type=int, default=0)
    ap.add_argument("--max-new-tokens", type=int, default=191)
    ap.add_argument("--no-repeat-ngram", type=int, default=3)
    ap.add_argument("--repetition-penalty", type=float, default=1.0)
    ap.add_argument("--bertscore", action="store_true")
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--num-workers", type=int, default=4)
    ap.add_argument("--amp", default="auto", choices=["auto", "fp16", "bf16", "off"])
    ap.add_argument("--device", default="auto")
    args = ap.parse_args()

    device = get_device(args.device)
    model, _ = load_model(args.ckpt, device)
    tax, splits = load_processed(args.data)
    records = splits[args.split]
    if args.stage == 1:
        eval_stage1(args, model, tax, records, device)
    else:
        eval_stage2(args, model, tax, records, device)


if __name__ == "__main__":
    main()
