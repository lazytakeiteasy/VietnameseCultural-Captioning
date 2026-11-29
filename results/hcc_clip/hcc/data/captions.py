"""Dựng các caption Level 3 (Object Description) từ annotation.

LƯU Ý QUAN TRỌNG: dataset VietCulturalVQA KHÔNG có sẵn các trường visual_caption /
composition_caption / attribute_caption / cultural_caption / historical_caption /
combined_caption. Dataset chỉ có mô tả ở mức ảnh (`image_analysis`, `cultural_context`) và
các cặp hỏi-đáp. Module này TẠO 6 loại caption từ đúng các trường đó (quy tắc ánh xạ ghi ở
DESIGN.md mục 2.3) và giữ chúng thành các trường riêng biệt.
"""
from __future__ import annotations

import re

CAPTION_TYPES = ["visual", "composition", "attribute", "cultural", "historical", "combined"]

_SENT_SPLIT = re.compile(r"(?<=[.!?…])\s+")


def _g(d, *keys, default=None):
    cur = d
    for k in keys:
        if not isinstance(cur, dict) or k not in cur:
            return default
        cur = cur[k]
    return default if cur is None else cur


def _text(x) -> str:
    if x is None:
        return ""
    if isinstance(x, (list, tuple)):
        return ", ".join(str(i).strip() for i in x if str(i).strip())
    return re.sub(r"\s+", " ", str(x)).strip()


def _sentence(s: str) -> str:
    s = _text(s)
    if s and s[-1] not in ".!?…":
        s += "."
    return s


def _join(*parts: str) -> str:
    return " ".join(p for p in (_sentence(x) for x in parts) if p)


def _dedupe_sentences(text: str) -> str:
    seen, out = set(), []
    for s in _SENT_SPLIT.split(text):
        key = re.sub(r"\W+", " ", s.lower()).strip()
        if key and key not in seen:
            seen.add(key)
            out.append(s)
    return " ".join(out)


def _truncate_words(text: str, max_words: int) -> str:
    """Cắt theo câu để không quá max_words từ (luôn giữ ít nhất câu đầu)."""
    out, n = [], 0
    for s in _SENT_SPLIT.split(text):
        w = len(s.split())
        if out and n + w > max_words:
            break
        out.append(s)
        n += w
    return " ".join(out)


def _best_cultural_significance(rec: dict, min_words: int = 8) -> str:
    """Lấy 1 câu `cultural_significance` đủ dài (bỏ các câu mẫu quá ngắn) từ các cặp QA."""
    best = ""
    for q in rec.get("questions", []) or []:
        s = _text(q.get("cultural_significance"))
        if len(s.split()) >= min_words and len(s) > len(best):
            best = s
    return best


def build_captions(rec: dict, combined_max_words: int = 150, min_words: int = 3) -> dict[str, str]:
    ia = rec.get("image_analysis") or {}
    cc = rec.get("cultural_context") or {}
    vd = ia.get("visual_details") or {}

    overall = _text(ia.get("overall_description"))
    identification = _text(ia.get("cultural_identification")) or _text(vd.get("cultural_identification"))
    composition = _text(vd.get("composition"))
    setting = _text(vd.get("setting"))
    colors = _text(vd.get("colors"))
    materials = _text(vd.get("materials"))
    main_objects = _text(ia.get("main_objects"))
    regional = _text(cc.get("regional_significance"))
    historical = _text(cc.get("historical_context"))
    modern = _text(cc.get("modern_relevance"))
    significance = _best_cultural_significance(rec)

    visual = _join(overall)
    comp = _join(composition, setting)
    attr_parts = []
    if main_objects:
        attr_parts.append(f"Các đối tượng chính trong ảnh gồm {main_objects}")
    if colors:
        attr_parts.append(f"Màu sắc nổi bật: {colors}")
    if materials:
        attr_parts.append(f"Chất liệu: {materials}")
    attribute = _join(*attr_parts)
    cultural = _join(identification, regional, modern, significance)
    hist = _join(historical)
    combined = _truncate_words(_dedupe_sentences(_join(overall, identification, historical, modern)),
                               combined_max_words)

    caps = {"visual": visual, "composition": comp, "attribute": attribute,
            "cultural": cultural, "historical": hist, "combined": combined}
    return {k: v for k, v in caps.items() if len(v.split()) >= min_words}


def caption_length_stats(all_caps: list[dict[str, str]]) -> dict:
    import numpy as np

    out = {}
    for t in CAPTION_TYPES:
        lens = [len(c[t].split()) for c in all_caps if t in c]
        if lens:
            out[t] = {"n": len(lens), "mean_words": round(float(np.mean(lens)), 1),
                      "p50": int(np.percentile(lens, 50)), "p95": int(np.percentile(lens, 95)),
                      "max": int(max(lens))}
        else:
            out[t] = {"n": 0}
    return out
