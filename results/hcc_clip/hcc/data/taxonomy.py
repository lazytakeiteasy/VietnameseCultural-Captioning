"""Taxonomy phân cấp: Level 1 = Cultural Category, Level 2 = Cultural Object.

Quy tắc (rút ra từ khảo sát dữ liệu thật):
  * Level 1 = thư mục `images/<category>/`  (12 nhóm).
  * Level 2 = thư mục `images/<category>/<object>/` (khoảng 500 đối tượng). KHÔNG dùng
    `image_analysis.main_objects` làm nhãn Level 2 vì đó là các thành phần phụ (lá dong, dây lạt...).
  * Quan hệ cha-con được đảm bảo theo cấu trúc: mỗi đối tượng thuộc đúng 1 category. Cùng một
    tên đối tượng có thể xuất hiện ở nhiều category (vd "hát dân ca"), nên id đối tượng là cặp
    (category, tên) chứ không phải riêng tên.
"""
from __future__ import annotations

import re
import statistics
import unicodedata
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path

from hcc.data.records import parse_image_path, record_uid, resolve_image_path
from hcc.utils import read_json, write_json

CATEGORY_VI = {
    "am_thuc": "Ẩm thực",
    "doi_song_hang_ngay": "Đời sống hằng ngày",
    "giao_thong": "Giao thông",
    "kien_truc": "Kiến trúc",
    "le_hoi": "Lễ hội",
    "nhac_cu": "Nhạc cụ",
    "phong_canh": "Phong cảnh",
    "the_thao_truyen_thong": "Thể thao truyền thống",
    "thu_cong_my_nghe": "Thủ công mỹ nghệ",
    "trang_phuc": "Trang phục",
    "tro_choi_dan_gian": "Trò chơi dân gian",
    "van_hoa_dan_gian": "Văn hoá dân gian",
}


def fold_ascii(s: str) -> str:
    """Bỏ dấu tiếng Việt, hạ chữ thường, giữ khoảng trắng (dùng để so khớp mềm)."""
    s = unicodedata.normalize("NFD", str(s))
    s = "".join(c for c in s if unicodedata.category(c) != "Mn")
    s = s.replace("đ", "d").replace("Đ", "D")
    s = re.sub(r"[_\-]+", " ", s)
    return re.sub(r"\s+", " ", s).strip().lower()


def norm_label(s: str) -> str:
    """Chuẩn hoá tên đối tượng: NFC, '_' -> ' ', gộp khoảng trắng, chữ thường (giữ dấu)."""
    s = unicodedata.normalize("NFC", str(s))
    s = re.sub(r"[_]+", " ", s)
    return re.sub(r"\s+", " ", s).strip().lower()


def _levenshtein(a: str, b: str, cap: int = 3) -> int:
    if abs(len(a) - len(b)) > cap:
        return cap + 1
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


@dataclass
class Taxonomy:
    categories: list[str]                 # id thư mục, vd "am_thuc"
    category_display: list[str]
    objects: list[dict]                   # {"name", "category", "display"}
    obj2cat: list[int]
    _obj_index: dict = field(default_factory=dict, repr=False)
    _cat_index: dict = field(default_factory=dict, repr=False)

    def __post_init__(self):
        self._cat_index = {c: i for i, c in enumerate(self.categories)}
        self._obj_index = {(o["category"], o["name"]): i for i, o in enumerate(self.objects)}

    # --- kích thước ---
    @property
    def n_cat(self) -> int:
        return len(self.categories)

    @property
    def n_obj(self) -> int:
        return len(self.objects)

    # --- tra cứu ---
    def cat_id(self, category_folder: str) -> int | None:
        return self._cat_index.get(category_folder.strip().lower())

    def obj_id(self, category_folder: str, object_folder: str) -> int | None:
        return self._obj_index.get((category_folder.strip().lower(), norm_label(object_folder)))

    def encode_path(self, image_path: str) -> tuple[int, int] | None:
        cat, obj = parse_image_path(image_path)
        if cat is None:
            return None
        c, o = self.cat_id(cat), self.obj_id(cat, obj)
        if c is None or o is None:
            return None
        return c, o

    def objects_of(self, cat_id: int) -> list[int]:
        return [i for i, c in enumerate(self.obj2cat) if c == cat_id]

    def obj_label(self, obj_id: int) -> str:
        return self.objects[obj_id]["display"]

    def cat_label(self, cat_id: int) -> str:
        return self.category_display[cat_id]

    # --- (de)serialize ---
    def to_dict(self) -> dict:
        return {
            "categories": self.categories,
            "category_display": self.category_display,
            "objects": self.objects,
            "obj2cat": self.obj2cat,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "Taxonomy":
        return cls(d["categories"], d["category_display"], d["objects"], d["obj2cat"])

    def save(self, path) -> None:
        write_json(self.to_dict(), path)

    @classmethod
    def load(cls, path) -> "Taxonomy":
        return cls.from_dict(read_json(path))

    def check_parent_child(self) -> list[str]:
        """Mọi đối tượng phải có đúng 1 category cha hợp lệ và khớp trường `category`."""
        errs = []
        for i, o in enumerate(self.objects):
            c = self.obj2cat[i]
            if not (0 <= c < self.n_cat):
                errs.append(f"object {i} có cha không hợp lệ: {c}")
            elif self.categories[c] != o["category"]:
                errs.append(f"object {i} ({o['name']}) lệch category: {self.categories[c]} != {o['category']}")
        return errs


def build_taxonomy(records: list[dict]) -> Taxonomy:
    obj_counter: Counter = Counter()
    raw_names: dict = defaultdict(Counter)
    cats: set[str] = set()
    for r in records:
        cat, obj = parse_image_path(r["image_path"])
        if cat is None:
            continue
        cat = cat.strip().lower()
        key = (cat, norm_label(obj))
        obj_counter[key] += 1
        raw_names[key][re.sub(r"_+", " ", obj).strip()] += 1
        cats.add(cat)
    categories = sorted(cats)
    cat_index = {c: i for i, c in enumerate(categories)}
    keys = sorted(obj_counter, key=lambda k: (cat_index[k[0]], k[1]))
    objects = [
        {"name": k[1], "category": k[0], "display": raw_names[k].most_common(1)[0][0]}
        for k in keys
    ]
    obj2cat = [cat_index[o["category"]] for o in objects]
    display = [CATEGORY_VI.get(c, c.replace("_", " ").capitalize()) for c in categories]
    return Taxonomy(categories, display, objects, obj2cat)


def validate_records(records: list[dict], taxonomy: Taxonomy | None = None,
                     image_root: str | Path | None = None, few_images: int = 10,
                     max_examples: int = 15) -> dict:
    """Kiểm tra chất lượng nhãn/annotation. Trả về dict báo cáo (JSON-serializable)."""
    rep: dict = {"n_records": len(records)}
    uids = [record_uid(r) for r in records if "image_path" in r]
    cnt = Counter(uids)
    rep["n_unique_uid"] = len(cnt)
    rep["duplicate_uids"] = [u for u, c in cnt.items() if c > 1][:max_examples]
    rep["n_duplicate_uids"] = sum(1 for c in cnt.values() if c > 1)

    unparsable, cat_mismatch, kw_mismatch = [], [], []
    missing_field = Counter()
    per_obj: Counter = Counter()
    for r in records:
        if "image_path" not in r:
            missing_field["image_path"] += 1
            continue
        cat, obj = parse_image_path(r["image_path"])
        if cat is None:
            unparsable.append(r["image_path"])
            continue
        per_obj[(cat.strip().lower(), norm_label(obj))] += 1
        if r.get("category") and fold_ascii(r["category"]).replace(" ", "_") != fold_ascii(cat).replace(" ", "_"):
            cat_mismatch.append((r["image_path"], r.get("category")))
        if r.get("keyword") and fold_ascii(r["keyword"]) != fold_ascii(obj):
            kw_mismatch.append((r["image_path"], r.get("keyword")))
        for f in ("image_analysis", "cultural_context"):
            if not r.get(f):
                missing_field[f] += 1
        if not r.get("keyword"):
            missing_field["keyword"] += 1
    rep["unparsable_paths"] = unparsable[:max_examples]
    rep["n_unparsable_paths"] = len(unparsable)
    rep["category_field_mismatch"] = cat_mismatch[:max_examples]
    rep["n_category_field_mismatch"] = len(cat_mismatch)
    rep["keyword_field_mismatch"] = kw_mismatch[:max_examples]
    rep["n_keyword_field_mismatch"] = len(kw_mismatch)
    rep["missing_fields"] = dict(missing_field)

    # tên đối tượng: trùng giữa các category, biến thể dấu, nghi lỗi chính tả
    by_name: dict = defaultdict(set)
    by_cat: dict = defaultdict(list)
    for (cat, name) in per_obj:
        by_name[name].add(cat)
        by_cat[cat].append(name)
    rep["object_names_in_multiple_categories"] = {n: sorted(c) for n, c in by_name.items() if len(c) > 1}
    accent_variants, typos = [], []
    for cat, names in by_cat.items():
        folded = defaultdict(list)
        for n in names:
            folded[fold_ascii(n)].append(n)
        accent_variants += [v for v in folded.values() if len(v) > 1]
        fk = sorted(folded)
        for i in range(len(fk)):
            for j in range(i + 1, len(fk)):
                if min(len(fk[i]), len(fk[j])) >= 6 and _levenshtein(fk[i], fk[j], cap=2) <= 2 \
                        and fk[i].split()[:1] == fk[j].split()[:1]:
                    typos.append((cat, folded[fk[i]][0], folded[fk[j]][0]))
    rep["accent_variant_objects"] = accent_variants[:max_examples]
    rep["possible_typo_pairs"] = typos[:max_examples]
    rep["n_possible_typo_pairs"] = len(typos)

    counts = sorted(per_obj.values())
    if counts:
        rep["images_per_object"] = {
            "n_objects": len(counts), "min": counts[0], "median": statistics.median(counts),
            "max": counts[-1], f"n_objects_lt_{few_images}": sum(1 for c in counts if c < few_images),
        }
    if taxonomy is not None:
        rep["taxonomy_errors"] = taxonomy.check_parent_child()
        rep["n_categories"], rep["n_objects"] = taxonomy.n_cat, taxonomy.n_obj
    if image_root is not None:
        missing = [record_uid(r) for r in records
                   if "image_path" in r and resolve_image_path(image_root, r["image_path"]) is None]
        rep["n_missing_images_on_disk"] = len(missing)
        rep["missing_images_examples"] = missing[:max_examples]
    return rep


def format_report(rep: dict) -> str:
    lines = ["=== BÁO CÁO CHẤT LƯỢNG DỮ LIỆU / NHÃN ==="]
    simple = [
        ("Số bản ghi", rep.get("n_records")), ("Số uid duy nhất", rep.get("n_unique_uid")),
        ("uid bị trùng", rep.get("n_duplicate_uids")),
        ("Đường dẫn không parse được", rep.get("n_unparsable_paths")),
        ("Lệch trường category vs thư mục", rep.get("n_category_field_mismatch")),
        ("Lệch trường keyword vs thư mục", rep.get("n_keyword_field_mismatch")),
        ("Số category / đối tượng", f"{rep.get('n_categories')} / {rep.get('n_objects')}"),
        ("Ảnh thiếu trên đĩa", rep.get("n_missing_images_on_disk", "(không kiểm tra)")),
        ("Cặp tên nghi lỗi chính tả", rep.get("n_possible_typo_pairs")),
    ]
    for k, v in simple:
        lines.append(f"  {k:36s}: {v}")
    lines.append(f"  Trường annotation thiếu: {rep.get('missing_fields')}")
    lines.append(f"  Ảnh / đối tượng: {rep.get('images_per_object')}")
    multi = rep.get("object_names_in_multiple_categories") or {}
    lines.append(f"  Tên đối tượng xuất hiện ở nhiều category ({len(multi)}): {multi}")
    if rep.get("accent_variant_objects"):
        lines.append(f"  Biến thể dấu cùng đối tượng: {rep['accent_variant_objects']}")
    if rep.get("possible_typo_pairs"):
        lines.append(f"  Nghi lỗi chính tả (cần xem tay): {rep['possible_typo_pairs']}")
    if rep.get("taxonomy_errors"):
        lines.append(f"  LỖI quan hệ cha-con: {rep['taxonomy_errors']}")
    return "\n".join(lines)
