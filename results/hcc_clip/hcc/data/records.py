"""Đọc annotation VietCulturalVQA và chuẩn hoá định danh ảnh.

Phát hiện quan trọng khi khảo sát dữ liệu thật:
  * `image_id` KHÔNG duy nhất toàn cục (mỗi thư mục đối tượng đánh lại từ 000001), nên
    định danh ảnh (uid) phải là `image_path` đã chuẩn hoá, không phải `image_id`.
  * `image_path` trong JSON có thể có tiền tố `data/` ("data/images/am_thuc/...") trong khi
    thư mục ảnh thực tế đặt ngay dưới root ("images/am_thuc/...").
  * Nhãn Level 1 / Level 2 được lấy từ cấu trúc thư mục `images/<category>/<object>/<file>`
    (nguồn đáng tin nhất, khớp với images_index.json), các trường `category`/`keyword` chỉ dùng
    để đối chiếu.
"""
from __future__ import annotations

from pathlib import Path
from typing import Iterable

from hcc.utils import read_json

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
SPLIT_NAMES = ("train", "val", "test")


def normalize_path(p: str) -> str:
    p = str(p).replace("\\", "/").strip()
    while p.startswith("./"):
        p = p[2:]
    if p.startswith("data/"):
        p = p[len("data/"):]
    return p


def parse_image_path(p: str) -> tuple[str | None, str | None]:
    """Trả về (category_folder, object_folder) từ đường dẫn ảnh, hoặc (None, None)."""
    parts = normalize_path(p).split("/")
    if "images" in parts:
        rest = parts[parts.index("images") + 1:]
        if len(rest) >= 3:
            return rest[0], rest[1]
    return None, None


def record_uid(rec: dict) -> str:
    return normalize_path(rec["image_path"])


def _extract_list(raw) -> list[dict]:
    if isinstance(raw, list):
        return raw
    if isinstance(raw, dict):
        for key in ("data", "samples", "annotations", "items", "images"):
            if key in raw and isinstance(raw[key], list):
                return raw[key]
        lists = [v for v in raw.values() if isinstance(v, list)]
        if len(lists) == 1:
            return lists[0]
    raise ValueError("Không nhận diện được cấu trúc file annotation (cần list các bản ghi ảnh).")


def load_annotations(path: str | Path) -> list[dict]:
    return _extract_list(read_json(path))


def load_official_splits(splits_dir: str | Path) -> dict[str, list[dict]]:
    """Đọc splits/train_data.json, val_data.json, test_data.json (hoặc train.json ...)."""
    splits_dir = Path(splits_dir)
    out: dict[str, list[dict]] = {}
    for name in SPLIT_NAMES:
        for cand in (f"{name}_data.json", f"{name}.json", f"{name}_data.jsonl"):
            f = splits_dir / cand
            if f.exists():
                out[name] = load_annotations(f)
                break
    missing = [n for n in SPLIT_NAMES if n not in out]
    if missing:
        raise FileNotFoundError(f"Thiếu file split {missing} trong {splits_dir}")
    return out


def resolve_image_path(root: str | Path, image_path: str) -> Path | None:
    root = Path(root)
    norm = normalize_path(image_path)
    for cand in (root / norm, root / image_path, root / "data" / norm):
        if cand.is_file():
            return cand
    return None


def dedupe_records(records: Iterable[dict]) -> tuple[list[dict], list[str]]:
    """Giữ bản ghi đầu tiên cho mỗi uid; trả về (records, danh sách uid bị trùng)."""
    seen: set[str] = set()
    out, dups = [], []
    for r in records:
        uid = record_uid(r)
        if uid in seen:
            dups.append(uid)
            continue
        seen.add(uid)
        out.append(r)
    return out, dups
