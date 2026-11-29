"""Hàm tiện ích dùng chung cho các script dòng lệnh."""
from __future__ import annotations

import sys
from pathlib import Path

from hcc.data.taxonomy import Taxonomy
from hcc.utils import read_jsonl


def configure_utf8_stdio() -> None:
    """Đảm bảo stdout/stderr có thể in Unicode tiếng Việt trên Windows."""
    for name in ("stdout", "stderr"):
        stream = getattr(sys, name, None)
        if stream is None:
            continue
        enc = (getattr(stream, "encoding", None) or "").lower().replace("-", "_")
        if enc in {"utf_8", "utf8", "utf_8_sig"}:
            continue
        try:
            stream.reconfigure(encoding="utf-8")
        except (AttributeError, ValueError, OSError, UnicodeError):
            pass


def tiny_clip_config() -> dict:
    """CLIP vision siêu nhỏ khởi tạo ngẫu nhiên - CHỈ để kiểm thử pipeline không cần tải trọng số."""
    from transformers import CLIPVisionConfig

    return CLIPVisionConfig(hidden_size=32, intermediate_size=64, num_hidden_layers=3, num_attention_heads=2,
                            image_size=32, patch_size=16, projection_dim=16).to_dict()


def load_processed(data_dir: str | Path):
    d = Path(data_dir)
    tax = Taxonomy.load(d / "taxonomy.json")
    splits = {k: read_jsonl(d / f"{k}.jsonl") for k in ("train", "val", "test") if (d / f"{k}.jsonl").exists()}
    return tax, splits


def add_common_args(ap) -> None:
    ap.add_argument("--data", required=True, help="thư mục dữ liệu đã xử lý (đầu ra của prepare_data.py)")
    ap.add_argument("--image-root", required=True, help="thư mục gốc dataset (chứa images/)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--clip", default="openai/clip-vit-base-patch32", help="tên HF hoặc thư mục local của CLIP")
    ap.add_argument("--local-files-only", action="store_true", help="không gọi mạng khi nạp CLIP")
    ap.add_argument("--tiny-clip", action="store_true", help="(kiểm thử) dùng CLIP nhỏ ngẫu nhiên")
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--num-workers", type=int, default=4)
    ap.add_argument("--amp", default="auto", choices=["auto", "fp16", "bf16", "off"])
    ap.add_argument("--device", default="auto")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--limit-train", type=int, default=0, help="(debug) chỉ dùng N mẫu train/val")
