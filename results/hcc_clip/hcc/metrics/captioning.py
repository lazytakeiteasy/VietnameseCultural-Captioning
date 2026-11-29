"""Metric đánh giá caption (tự cài đặt, không cần Java/coco-caption).

Token hoá cho tiếng Việt: chữ thường, bỏ dấu câu, tách theo khoảng trắng (mức ÂM TIẾT).
Nếu muốn mức TỪ, hãy tách từ trước (pyvi/underthesea) rồi truyền chuỗi đã nối bằng '_'.

Khác biệt cần ghi chú trong báo cáo:
  * METEOR ở đây chỉ dùng khớp chính xác (không stemming/đồng nghĩa vì WordNet không phủ tiếng
    Việt) => điểm KHÔNG so sánh trực tiếp với METEOR chính thức.
  * Dataset chỉ có 1 caption tham chiếu cho mỗi ảnh và mỗi loại => BLEU/CIDEr thấp hơn so với các
    benchmark nhiều tham chiếu (COCO có 5).
"""
from __future__ import annotations

import math
import re
import unicodedata
from collections import Counter, defaultdict

import numpy as np

from hcc.data.taxonomy import fold_ascii


def tokenize_metric(text: str) -> list[str]:
    text = unicodedata.normalize("NFC", str(text)).lower()
    return re.sub(r"[^\w\s]", " ", text).split()


def _ngrams(tokens: list[str], n: int) -> Counter:
    return Counter(tuple(tokens[i:i + n]) for i in range(len(tokens) - n + 1))


# ----------------------------------------------------------------------------- BLEU
def bleu_scores(refs: list[list[list[str]]], hyps: list[list[str]], max_n: int = 4) -> dict[str, float]:
    clipped = [0] * max_n
    total = [0] * max_n
    hyp_len = ref_len = 0
    for rs, h in zip(refs, hyps):
        hyp_len += len(h)
        ref_len += min((abs(len(r) - len(h)), len(r)) for r in rs)[1]
        for n in range(1, max_n + 1):
            hc = _ngrams(h, n)
            max_ref: Counter = Counter()
            for r in rs:
                for g, c in _ngrams(r, n).items():
                    if c > max_ref[g]:
                        max_ref[g] = c
            clipped[n - 1] += sum(min(c, max_ref[g]) for g, c in hc.items())
            total[n - 1] += sum(hc.values())
    if hyp_len == 0:
        return {f"BLEU-{k}": 0.0 for k in range(1, max_n + 1)}
    bp = 1.0 if hyp_len > ref_len else math.exp(1 - ref_len / hyp_len)
    out = {}
    for k in range(1, max_n + 1):
        if any(t == 0 for t in total[:k]):
            out[f"BLEU-{k}"] = 0.0
            continue
        logp = sum(math.log(max(clipped[n], 1e-9) / total[n]) for n in range(k)) / k
        out[f"BLEU-{k}"] = bp * math.exp(logp)
    return out


# ----------------------------------------------------------------------------- ROUGE-L
def _lcs_len(a: list[str], b: list[str]) -> int:
    if not a or not b:
        return 0
    prev = [0] * (len(b) + 1)
    for x in a:
        cur = [0]
        for j, y in enumerate(b, 1):
            cur.append(prev[j - 1] + 1 if x == y else max(prev[j], cur[j - 1]))
        prev = cur
    return prev[-1]


def rouge_l(refs: list[list[list[str]]], hyps: list[list[str]], beta: float = 1.2) -> float:
    scores = []
    for rs, h in zip(refs, hyps):
        best = 0.0
        for r in rs:
            lcs = _lcs_len(h, r)
            if lcs == 0:
                continue
            p, rec = lcs / len(h), lcs / len(r)
            best = max(best, (1 + beta ** 2) * p * rec / (rec + beta ** 2 * p))
        scores.append(best)
    return float(np.mean(scores)) if scores else 0.0


# ----------------------------------------------------------------------------- METEOR (exact)
def _meteor_single(h: list[str], r: list[str], alpha: float = 0.9, beta: float = 3.0, gamma: float = 0.5) -> float:
    if not h or not r:
        return 0.0
    pos: dict[str, list[int]] = defaultdict(list)
    for j, t in enumerate(r):
        pos[t].append(j)
    used = [False] * len(r)
    matches: list[tuple[int, int]] = []  # (chỉ số hyp, chỉ số ref)
    last = -1
    for i, t in enumerate(h):
        cands = [j for j in pos.get(t, []) if not used[j]]
        if not cands:
            continue
        nxt = [j for j in cands if j == last + 1]
        after = [j for j in cands if j > last]
        j = nxt[0] if nxt else (after[0] if after else cands[0])
        used[j] = True
        matches.append((i, j))
        last = j
    m = len(matches)
    if m == 0:
        return 0.0
    p, rec = m / len(h), m / len(r)
    fmean = p * rec / (alpha * p + (1 - alpha) * rec)
    chunks = 1
    for (i0, j0), (i1, j1) in zip(matches, matches[1:]):
        if not (i1 == i0 + 1 and j1 == j0 + 1):
            chunks += 1
    penalty = gamma * (chunks / m) ** beta
    return fmean * (1 - penalty)


def meteor_exact(refs: list[list[list[str]]], hyps: list[list[str]]) -> float:
    scores = [max(_meteor_single(h, r) for r in rs) for rs, h in zip(refs, hyps)]
    return float(np.mean(scores)) if scores else 0.0


# ----------------------------------------------------------------------------- CIDEr-D
def cider_d(refs: list[list[list[str]]], hyps: list[list[str]], n: int = 4, sigma: float = 6.0) -> float:
    """CIDEr-D (theo cài đặt chuẩn của coco-caption); df tính trên tập tham chiếu đang đánh giá."""
    def count_all(tokens):
        c: Counter = Counter()
        for k in range(1, n + 1):
            c.update(_ngrams(tokens, k))
        return c

    df: Counter = Counter()
    for rs in refs:
        seen = set()
        for r in rs:
            seen.update(count_all(r).keys())
        df.update(seen)
    ref_len = np.log(float(len(refs)))

    def to_vec(tokens):
        vec = [defaultdict(float) for _ in range(n)]
        norm = [0.0] * n
        length = 0
        for g, tf in count_all(tokens).items():
            k = len(g) - 1
            d = np.log(max(1.0, df[g]))
            vec[k][g] = float(tf) * (ref_len - d)
            norm[k] += vec[k][g] ** 2
            if k == 1:
                length += tf
        return vec, [math.sqrt(x) for x in norm], length

    def sim(vh, vr, nh, nr, lh, lr):
        delta = float(lh - lr)
        val = np.zeros(n)
        for k in range(n):
            for g, _ in vh[k].items():
                val[k] += min(vh[k][g], vr[k][g]) * vr[k][g]
            if nh[k] != 0 and nr[k] != 0:
                val[k] /= nh[k] * nr[k]
            val[k] *= math.e ** (-(delta ** 2) / (2 * sigma ** 2))
        return val

    scores = []
    for rs, h in zip(refs, hyps):
        vh, nh, lh = to_vec(h)
        score = np.zeros(n)
        for r in rs:
            vr, nr, lr = to_vec(r)
            score += sim(vh, vr, nh, nr, lh, lr)
        scores.append(float(np.mean(score)) / len(rs) * 10.0)
    return float(np.mean(scores)) if scores else 0.0


# ----------------------------------------------------------------------------- chẩn đoán
def diagnostics(hyps: list[list[str]], hyp_texts: list[str], obj_names: list[str] | None = None) -> dict:
    lens = [len(h) for h in hyps]
    rep4, tot4 = 0, 0
    for h in hyps:
        g = _ngrams(h, 4)
        tot4 += sum(g.values())
        rep4 += sum(c - 1 for c in g.values() if c > 1)
    out = {
        "avg_len_words": float(np.mean(lens)) if lens else 0.0,
        "repeat_4gram_rate": rep4 / tot4 if tot4 else 0.0,
        "unique_caption_ratio": len(set(hyp_texts)) / max(1, len(hyp_texts)),
    }
    if obj_names is not None:
        hit = [fold_ascii(o) in fold_ascii(t) for o, t in zip(obj_names, hyp_texts)]
        out["object_name_mention_rate"] = float(np.mean(hit)) if hit else 0.0
    return out


def bertscore(cands: list[str], refs: list[str], model_type: str = "xlm-roberta-base",
              num_layers: int | None = 9, batch_size: int = 32, device: str | None = None) -> dict | None:
    """BERTScore (tuỳ chọn). Cần `pip install bert-score` và tải được model; nếu không, trả về None."""
    try:
        from bert_score import score as bscore
    except ImportError:
        return None
    try:
        P, R, F = bscore(cands, refs, model_type=model_type, num_layers=num_layers,
                         batch_size=batch_size, device=device, verbose=False)
    except Exception as e:  # thiếu mạng/model
        print(f"[BERTScore] bỏ qua: {e}")
        return None
    return {"BERTScore_P": float(P.mean()), "BERTScore_R": float(R.mean()), "BERTScore_F1": float(F.mean())}


def evaluate_captions(refs_text: list, hyps_text: list[str], obj_names: list[str] | None = None,
                      use_bertscore: bool = False, bert_kwargs: dict | None = None) -> dict:
    """refs_text[i] là str hoặc list[str] (nhiều tham chiếu)."""
    refs = [[tokenize_metric(r) for r in ([x] if isinstance(x, str) else x)] for x in refs_text]
    hyps = [tokenize_metric(h) for h in hyps_text]
    res: dict = {"n": len(hyps)}
    res.update(bleu_scores(refs, hyps))
    res["METEOR_exact"] = meteor_exact(refs, hyps)
    res["ROUGE-L"] = rouge_l(refs, hyps)
    res["CIDEr-D"] = cider_d(refs, hyps)
    res.update(diagnostics(hyps, hyps_text, obj_names))
    if use_bertscore:
        flat_refs = [x if isinstance(x, str) else x[0] for x in refs_text]
        bs = bertscore(hyps_text, flat_refs, **(bert_kwargs or {}))
        if bs:
            res.update(bs)
    return res
