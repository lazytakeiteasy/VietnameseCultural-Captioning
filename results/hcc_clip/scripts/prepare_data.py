#!/usr/bin/env python
"""Chuẩn bị dữ liệu cho cả hai giai đoạn.

Đầu ra trong --out:
  train.jsonl / val.jsonl / test.jsonl   bản ghi đã xử lý (nhãn L1/L2 + 6 loại caption)
  taxonomy.json                          taxonomy phân cấp (Level 1 -> Level 2)
  tokenizer.model / tokenizer.vocab      SentencePiece, chỉ huấn luyện trên caption TRAIN
  reports/*.json|txt                     báo cáo chất lượng nhãn, rò rỉ, thống kê caption và tập chia

Ví dụ:
  python scripts/prepare_data.py --root /kaggle/input/viet-culture-vqa --out data_processed
  python scripts/prepare_data.py --root ... --out ... --resplit      # chia lại theo nhóm ảnh gần giống
"""
import argparse
import sys
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from hcc.cli_utils import configure_utf8_stdio  # noqa: E402
from hcc.data.captions import CAPTION_TYPES, build_captions, caption_length_stats  # noqa: E402

configure_utf8_stdio()
from hcc.data.records import (SPLIT_NAMES, dedupe_records, load_annotations, load_official_splits,  # noqa: E402
                              record_uid, resolve_image_path)
from hcc.data.splits import check_splits, compute_hashes, resplit  # noqa: E402
from hcc.data.taxonomy import build_taxonomy, format_report, validate_records  # noqa: E402
from hcc.data.tokenizer import CaptionTokenizer  # noqa: E402
from hcc.utils import seed_everything, write_json, write_jsonl  # noqa: E402


def find_annotation(root: Path) -> Path | None:
    for c in ("annotations/vietnamese_vqa_dataset.json", "vietnamese_vqa_dataset.json"):
        if (root / c).exists():
            return root / c
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True, help="thư mục gốc dataset (chứa images/, splits/, annotations/)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--ann", default=None, help="file annotation đầy đủ (mặc định: tự tìm trong root)")
    ap.add_argument("--splits-dir", default=None, help="mặc định root/splits")
    ap.add_argument("--resplit", action="store_true", help="bỏ split chính thức, chia lại theo nhóm ảnh gần giống")
    ap.add_argument("--ratios", type=float, nargs=3, default=(0.75, 0.15, 0.10))
    ap.add_argument("--no-hash", action="store_true", help="bỏ qua băm ảnh (không kiểm tra ảnh gần giống)")
    ap.add_argument("--hash-thresh", type=int, default=4, help="ngưỡng Hamming (64-bit dHash) coi là gần giống")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--vocab-size", type=int, default=8000)
    ap.add_argument("--sp-type", default="unigram", choices=["unigram", "bpe"])
    ap.add_argument("--combined-max-words", type=int, default=150)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--limit", type=int, default=0, help="chỉ lấy N bản ghi đầu (debug)")
    args = ap.parse_args()

    seed_everything(args.seed)
    root, out = Path(args.root), Path(args.out)
    rep_dir = out / "reports"
    rep_dir.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------ 1. nạp bản ghi
    splits_dir = Path(args.splits_dir) if args.splits_dir else root / "splits"
    official: dict[str, list[dict]] | None = None
    if not args.resplit and splits_dir.exists():
        try:
            official = load_official_splits(splits_dir)
        except FileNotFoundError as e:
            print(f"[!] {e} -> sẽ chia lại thay vì dùng split chính thức")
    if official is not None:
        records, split_of, n_overlap = [], {}, 0
        for name in SPLIT_NAMES:                       # ưu tiên train > val > test khi trùng uid
            for r in official[name]:
                u = record_uid(r)
                if u in split_of:
                    n_overlap += 1
                    continue
                split_of[u] = name
                records.append(r)
        print(f"Dùng split chính thức: { {k: len(v) for k, v in official.items()} } (uid trùng giữa các tập bị loại: {n_overlap})")
    else:
        ann = Path(args.ann) if args.ann else find_annotation(root)
        if ann is None:
            sys.exit("Không tìm thấy file annotation; truyền --ann")
        records, dups = dedupe_records(load_annotations(ann))
        split_of, n_overlap = {}, len(dups)
        print(f"Nạp {len(records)} bản ghi từ {ann} (trùng uid: {len(dups)}); sẽ chia lại.")
    if args.limit:
        records = records[: args.limit]

    # ------------------------------------------------------------ 2. taxonomy + kiểm tra nhãn
    tax = build_taxonomy(records)
    tax.save(out / "taxonomy.json")
    rep = validate_records(records, tax, image_root=root)
    write_json(rep, rep_dir / "label_quality.json")
    text = format_report(rep)
    (rep_dir / "label_quality.txt").write_text(text, encoding="utf-8")
    print(text)

    # ------------------------------------------------------------ 3. bản ghi đã xử lý (bỏ ảnh thiếu)
    processed, paths, dropped = [], [], []
    for r in records:
        p = resolve_image_path(root, r["image_path"])
        enc = tax.encode_path(r["image_path"])
        if p is None or enc is None:
            dropped.append(record_uid(r))
            continue
        cat_i, obj_i = enc
        processed.append({
            "uid": record_uid(r), "image_path": record_uid(r), "cat": tax.categories[cat_i],
            "obj": tax.objects[obj_i]["name"], "cat_id": cat_i, "obj_id": obj_i,
            "captions": build_captions(r, args.combined_max_words),
        })
        paths.append(p)
    print(f"Giữ {len(processed)} bản ghi; loại {len(dropped)} (thiếu ảnh hoặc không parse được nhãn)")

    # ------------------------------------------------------------ 4. băm ảnh + rò rỉ + chia
    uids = [r["uid"] for r in processed]
    hashes = None
    if not args.no_hash:
        print("Băm ảnh (dHash) để phát hiện ảnh gần giống ...")
        hashes, failed = compute_hashes(paths, workers=args.workers)
        if failed:
            print(f"[!] {len(failed)} ảnh không đọc được khi băm")
    hmap = dict(zip(uids, [int(h) for h in hashes])) if hashes is not None else None

    split_report = {}
    if official is not None:
        cur = {k: [u for u in uids if split_of.get(u) == k] for k in SPLIT_NAMES}
        split_report["official"] = check_splits(cur, hmap, args.hash_thresh)
        split = {k: [i for i, u in enumerate(uids) if split_of.get(u) == k] for k in SPLIT_NAMES}
        if hmap is not None:
            frac = split_report["official"]["frac_eval_images_with_near_dup_in_train"]
            print(f"Rò rỉ ảnh gần giống (split chính thức) - tỉ lệ ảnh val/test có bản sao ở train: {frac}")
            if any(v > 0.01 for v in frac.values()):
                print("[!] Có rò rỉ đáng kể -> cân nhắc chạy lại với --resplit")
    else:
        obj_ids = [r["obj_id"] for r in processed]
        split = resplit(uids, obj_ids, hashes, tuple(args.ratios), args.hash_thresh, args.seed)
        new = {k: [uids[i] for i in v] for k, v in split.items()}
        split_report["resplit"] = check_splits(new, hmap, args.hash_thresh)
    for k in SPLIT_NAMES:
        for i in split[k]:
            processed[i]["split"] = k
    by_split = {k: [processed[i] for i in split[k]] for k in SPLIT_NAMES}
    for k, v in by_split.items():
        write_jsonl(v, out / f"{k}.jsonl")

    # thống kê tập chia
    stats = {}
    train_objs = {r["obj_id"] for r in by_split["train"]}
    for k, v in by_split.items():
        objs = Counter(r["obj_id"] for r in v)
        stats[k] = {"n_images": len(v), "n_objects": len(objs), "min_per_object": min(objs.values()) if objs else 0,
                    "n_with_captions": sum(1 for r in v if r["captions"])}
        if k != "train":
            stats[k]["objects_not_in_train"] = sorted(set(objs) - train_objs)[:20]
    stats["objects_total"] = tax.n_obj
    stats["objects_without_val_or_test"] = [tax.objects[o]["display"] for o in range(tax.n_obj)
                                            if not any(o in {r["obj_id"] for r in by_split[s]} for s in ("val", "test"))][:30]
    write_json({"split_stats": stats, **split_report, "n_uid_overlap_removed": n_overlap, "dropped": dropped[:50]},
               rep_dir / "split_report.json")
    print("Thống kê tập chia:", {k: stats[k] for k in SPLIT_NAMES})

    # ------------------------------------------------------------ 5. thống kê caption + tokenizer (chỉ TRAIN)
    cap_stats = caption_length_stats([r["captions"] for r in processed])
    write_json(cap_stats, rep_dir / "caption_stats.json")
    print("Độ dài caption (số từ):", {t: (s.get("mean_words"), s.get("p95")) for t, s in cap_stats.items()})
    train_texts = [t for r in by_split["train"] for t in r["captions"].values()]
    if not train_texts:
        sys.exit("Không có caption nào ở tập train - kiểm tra lại annotation.")
    tok = CaptionTokenizer.train(train_texts, out / "tokenizer", args.vocab_size, args.sp_type)
    lens = [len(tok.encode(r["captions"]["combined"])) for r in by_split["train"] if "combined" in r["captions"]]
    if lens:
        print(f"Tokenizer vocab={tok.vocab_size}; độ dài combined (token) p50={int(np.percentile(lens, 50))} "
              f"p95={int(np.percentile(lens, 95))} max={max(lens)}  -> chọn --max-len >= p95 + 1")
    print(f"Xong. Dữ liệu đã xử lý nằm ở {out}")


if __name__ == "__main__":
    main()
