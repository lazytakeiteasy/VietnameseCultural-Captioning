"""Kiểm tra rò rỉ giữa train/val/test và chia lại tập dữ liệu an toàn.

Các nguy cơ rò rỉ cần chặn:
  1. cùng một ảnh (uid) xuất hiện ở nhiều tập;
  2. ảnh trùng/gần giống (crawl lặp, cắt/resize nhẹ) nằm ở các tập khác nhau;
  3. tokenizer / từ điển được huấn luyện trên caption của val/test (đã chặn trong prepare_data).

Phát hiện ảnh gần giống bằng dHash 64-bit (chỉ cần Pillow + numpy) và khoảng cách Hamming.
Lưu ý: dHash kém tin cậy với ảnh gần như đồng màu (nhiều bit bằng 0) - hiếm trong ảnh thật.
"""
from __future__ import annotations

import random
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image

_POP8 = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)


def dhash64(path: str | Path, hash_size: int = 8) -> int:
    with Image.open(path) as im:
        try:
            im.draft("L", (hash_size * 8, hash_size * 8))  # giải mã JPEG nhanh hơn
        except Exception:
            pass
        im = im.convert("L").resize((hash_size + 1, hash_size), Image.BILINEAR)
        px = np.asarray(im, dtype=np.int16)
    bits = (px[:, 1:] > px[:, :-1]).flatten()
    return int.from_bytes(np.packbits(bits).tobytes(), "big")


def compute_hashes(paths: list[str | Path], workers: int = 8) -> tuple[np.ndarray, list[int]]:
    """Trả về (mảng uint64, danh sách chỉ số ảnh không đọc được)."""
    def one(p):
        try:
            return dhash64(p)
        except Exception:
            return None

    with ThreadPoolExecutor(max_workers=workers) as ex:
        res = list(ex.map(one, paths))
    failed = [i for i, h in enumerate(res) if h is None]
    arr = np.array([0 if h is None else h for h in res], dtype=np.uint64)
    return arr, failed


def popcount64(x: np.ndarray) -> np.ndarray:
    b = np.ascontiguousarray(x).view(np.uint8).reshape(*x.shape, 8)
    return _POP8[b].sum(axis=-1)


def near_duplicate_pairs(hashes: np.ndarray, thresh: int = 4, chunk: int = 256,
                         skip: set[int] | None = None) -> list[tuple[int, int, int]]:
    """Mọi cặp (i<j) có khoảng cách Hamming <= thresh."""
    n = len(hashes)
    pairs: list[tuple[int, int, int]] = []
    skip = skip or set()
    for s in range(0, n, chunk):
        block = hashes[s:s + chunk]
        d = popcount64(block[:, None] ^ hashes[None, :])
        ii, jj = np.nonzero(d <= thresh)
        for a, b in zip(ii.tolist(), jj.tolist()):
            i = s + a
            if b > i and i not in skip and b not in skip:
                pairs.append((i, b, int(d[a, b])))
    return pairs


class UnionFind:
    def __init__(self, n: int):
        self.p = list(range(n))

    def find(self, x: int) -> int:
        while self.p[x] != x:
            self.p[x] = self.p[self.p[x]]
            x = self.p[x]
        return x

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.p[rb] = ra


def check_splits(split_uids: dict[str, list[str]], hashes: dict[str, int] | None = None,
                 thresh: int = 4, max_examples: int = 10) -> dict:
    """Báo cáo rò rỉ giữa các tập. `hashes` ánh xạ uid -> dHash (có thể None để chỉ kiểm tra uid)."""
    rep: dict = {"sizes": {k: len(v) for k, v in split_uids.items()}}
    names = list(split_uids)
    sets = {k: set(v) for k, v in split_uids.items()}
    rep["uid_overlap"] = {f"{a}&{b}": len(sets[a] & sets[b])
                          for i, a in enumerate(names) for b in names[i + 1:]}
    if hashes is None:
        return rep
    all_uids, labels = [], []
    for k in names:
        for u in split_uids[k]:
            if u in hashes:
                all_uids.append(u)
                labels.append(k)
    arr = np.array([hashes[u] for u in all_uids], dtype=np.uint64)
    pairs = near_duplicate_pairs(arr, thresh)
    cross = Counter()
    examples = []
    leaked: dict[str, set[int]] = defaultdict(set)
    for i, j, d in pairs:
        a, b = labels[i], labels[j]
        if a != b:
            key = "&".join(sorted((a, b)))
            cross[key] += 1
            if len(examples) < max_examples:
                examples.append((all_uids[i], all_uids[j], d))
            for tgt, other, idx in ((a, b, i), (b, a, j)):
                if tgt != "train" and other == "train":
                    leaked[tgt].add(idx)
    rep["hamming_threshold"] = thresh
    rep["n_near_dup_pairs_total"] = len(pairs)
    rep["near_dup_pairs_across_splits"] = dict(cross)
    rep["frac_eval_images_with_near_dup_in_train"] = {
        k: round(len(leaked[k]) / max(1, rep["sizes"].get(k, 1)), 4) for k in names if k != "train"
    }
    rep["examples"] = examples
    return rep


def resplit(uids: list[str], obj_ids: list[int], hashes: np.ndarray | None,
            ratios: tuple[float, float, float] = (0.75, 0.15, 0.10), thresh: int = 4,
            seed: int = 42, min_per_object_for_eval: int = 5) -> dict[str, list[int]]:
    """Chia lại theo NHÓM ảnh gần giống, phân tầng theo đối tượng (Level 2).

    Mỗi nhóm (thành phần liên thông của đồ thị near-duplicate) được đưa nguyên vẹn vào một tập,
    nên không thể có cặp ảnh gần giống nằm ở hai tập khác nhau. Đối tượng có quá ít ảnh
    (< min_per_object_for_eval) chỉ vào train để tránh val/test không có mẫu.
    Trả về dict {"train"|"val"|"test": [chỉ số trong `uids`]}.
    """
    n = len(uids)
    uf = UnionFind(n)
    if hashes is not None:
        for i, j, _ in near_duplicate_pairs(hashes, thresh):
            uf.union(i, j)
    comp_members: dict[int, list[int]] = defaultdict(list)
    for i in range(n):
        comp_members[uf.find(i)].append(i)
    by_obj: dict[int, list[int]] = defaultdict(list)
    for i, o in enumerate(obj_ids):
        by_obj[o].append(i)

    rng = random.Random(seed)
    assign: list[str | None] = [None] * n
    for obj in sorted(by_obj):
        idxs = by_obj[obj]
        m = len(idxs)
        if m >= min_per_object_for_eval:
            n_test = max(1, round(ratios[2] * m))
            n_val = max(1, round(ratios[1] * m))
        else:
            n_test = n_val = 0
        counts = Counter(assign[i] for i in idxs if assign[i] is not None)
        roots = sorted({uf.find(i) for i in idxs})
        rng.shuffle(roots)
        for r in roots:
            members = comp_members[r]
            if assign[members[0]] is not None:
                continue
            d_test, d_val = n_test - counts["test"], n_val - counts["val"]
            if d_test > 0 and d_test >= d_val:
                s = "test"
            elif d_val > 0:
                s = "val"
            else:
                s = "train"
            for i in members:
                assign[i] = s
            counts[s] += sum(1 for i in members if obj_ids[i] == obj)
    out: dict[str, list[int]] = {"train": [], "val": [], "test": []}
    for i, s in enumerate(assign):
        out[s or "train"].append(i)
    return out
