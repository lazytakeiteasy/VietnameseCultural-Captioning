#!/usr/bin/env python
"""Gộp kết quả các thí nghiệm A-E thành bảng markdown.

  python scripts/compare_experiments.py --runs A=runs/A/eval B=runs/B/eval C=runs/C/eval D=runs/D/eval \
         --split test --type combined
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from hcc.cli_utils import configure_utf8_stdio  # noqa: E402

configure_utf8_stdio()

METRICS = ["BLEU-4", "METEOR_exact", "ROUGE-L", "CIDEr-D", "BERTScore_F1", "object_name_mention_rate"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True, help="TÊN=thư_mục_eval")
    ap.add_argument("--split", default="test")
    ap.add_argument("--type", default="combined")
    ap.add_argument("--out", default=None, help="ghi bảng ra file .md")
    args = ap.parse_args()

    lines = []
    for src, title in (("gt", "Điều kiện bằng nhãn THẬT (trần chất lượng)"),
                       ("pred", "Điều kiện bằng nhãn DỰ ĐOÁN (thực tế triển khai)")):
        rows = []
        for item in args.runs:
            name, d = item.split("=", 1)
            f = Path(d) / f"eval_{args.split}_{src}_{args.type}.json"
            if f.exists():
                rows.append((name, json.loads(f.read_text(encoding="utf-8"))))
        if not rows:
            continue
        cols = [m for m in METRICS if any(m in r for _, r in rows)]
        lines += [f"### {title} - loại caption `{args.type}`, tập {args.split}", "",
                  "| Exp | " + " | ".join(cols) + " | cls obj acc |", "|" + "---|" * (len(cols) + 2)]
        for name, r in rows:
            lines.append(f"| {name} | " + " | ".join(f"{r[m]:.4f}" if m in r else "-" for m in cols)
                         + f" | {r.get('cls_obj_acc', float('nan')):.3f} |")
        lines.append("")
    text = "\n".join(lines) if lines else "Không tìm thấy file eval nào."
    print(text)
    if args.out:
        Path(args.out).write_text(text, encoding="utf-8")


if __name__ == "__main__":
    main()
