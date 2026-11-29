#!/usr/bin/env python
"""Suy luận: ảnh -> CLIP -> Level 1 -> Level 2 -> (điều kiện hoá) -> caption.

  python scripts/inference.py --ckpt runs/C/best.pt --image a.jpg b.jpg --caption-types combined,historical

Chạy hoàn toàn offline khi đã có checkpoint (encoder được dựng lại từ cấu hình lưu trong .pt).
Checkpoint giai đoạn 1 chỉ cho kết quả phân loại; checkpoint giai đoạn 2 cho thêm caption.
"""
import argparse
import json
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--image", nargs="+", required=True)
    ap.add_argument("--tokenizer", default=None, help="mặc định <thư mục ckpt>/tokenizer.model")
    ap.add_argument("--caption-types", default="combined", help="vd combined,visual,cultural hoặc all")
    ap.add_argument("--topk", type=int, default=3)
    ap.add_argument("--decode", default="joint", choices=["joint", "topdown", "flat"])
    ap.add_argument("--max-new-tokens", type=int, default=191)
    ap.add_argument("--no-repeat-ngram", type=int, default=3)
    ap.add_argument("--repetition-penalty", type=float, default=1.0)
    ap.add_argument("--temperature", type=float, default=0.0, help=">0 để lấy mẫu ngẫu nhiên thay vì greedy")
    ap.add_argument("--top-p", type=float, default=1.0)
    ap.add_argument("--device", default="auto")
    args = ap.parse_args()

    device = get_device(args.device)
    model, _ = load_model(args.ckpt, device)
    tax = model.taxonomy
    tf = build_transform(model.backbone.image_size, train=False)
    tokenizer, types = None, []
    if model.decoder is not None:
        tok_path = Path(args.tokenizer) if args.tokenizer else Path(args.ckpt).parent / "tokenizer.model"
        tokenizer = CaptionTokenizer(tok_path)
        types = CAPTION_TYPES if args.caption_types == "all" else args.caption_types.split(",")
    specials = ()
    if tokenizer is not None:
        specials = tuple([tokenizer.unk_id, tokenizer.bos_id, *tokenizer.type_ids.values()])

    results = []
    for path in args.image:
        x = tf(Image.open(path).convert("RGB")).unsqueeze(0).to(device)
        with torch.no_grad():
            _, cl, ol = model.features(x)
            dec = model.classifier.decode(cl, ol, args.decode)
        cat_p, obj_p = dec["cat_logp"][0].exp(), dec["joint_logp"][0].exp()
        ck, ok = cat_p.topk(min(args.topk, tax.n_cat)), obj_p.topk(min(args.topk, tax.n_obj))
        res = {
            "image": path,
            "level1_category": {
                "prediction": tax.cat_label(int(dec["cat"][0])),
                "topk": [{"label": tax.cat_label(int(i)), "prob": round(float(p), 4)} for p, i in zip(ck.values, ck.indices)],
            },
            "level2_object": {
                "prediction": tax.obj_label(int(dec["obj"][0])),
                "parent_category": tax.cat_label(tax.obj2cat[int(dec["obj"][0])]),
                "topk": [{"label": tax.obj_label(int(i)), "parent": tax.cat_label(tax.obj2cat[int(i)]),
                          "prob": round(float(p), 4)} for p, i in zip(ok.values, ok.indices)],
            },
        }
        if tokenizer is not None:
            caps = {}
            for t in types:
                out = model.generate(x, torch.tensor([tokenizer.type_token_id(t)], device=device),
                                     cond_source="pred", decode=args.decode, eos_id=tokenizer.eos_id,
                                     ban_ids=specials, max_new_tokens=args.max_new_tokens, min_new_tokens=8,
                                     no_repeat_ngram=args.no_repeat_ngram, repetition_penalty=args.repetition_penalty,
                                     temperature=args.temperature, top_p=args.top_p)
                caps[t] = tokenizer.decode(out["ids"][0])
            res["captions"] = caps
        results.append(res)
    print(json.dumps(results, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
