"""Schema chung (hợp đồng dữ liệu) cho mọi bảng trung gian của dự án.

Mọi module (TV2–TV5) đọc/ghi qua các bảng định nghĩa ở đây. Khóa chung:
    review_id  — khóa chính của review (chuỗi)
    user_id    — người viết review (chuỗi)
    product_id — sản phẩm/nhà hàng/khách sạn (chuỗi)
    snapshot_id — mốc cắt thời gian (chuỗi 'YYYY-MM-DD' của ngày cutoff)
    group_id   — nhóm ứng viên (chuỗi, duy nhất trong toàn dự án,
                 nên có tiền tố phương pháp + snapshot, vd 'fpg_2011-06-05_00017')

Quy ước nhãn: label = 1 nếu Yelp *lọc* (filtered, nghi ngờ giả), 0 nếu *recommended*.
Lưu ý: đây là nhãn của bộ lọc Yelp, chỉ là nhãn gần đúng, không phải sự thật tuyệt đối.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import pandas as pd


@dataclass(frozen=True)
class Column:
    name: str
    dtype: str           # dtype pandas mong đợi
    nullable: bool = False
    desc: str = ""


@dataclass(frozen=True)
class TableSchema:
    name: str
    columns: tuple[Column, ...]
    primary_key: tuple[str, ...]
    desc: str = ""
    allow_extra: bool = False   # bảng feature được phép có thêm cột

    @property
    def column_names(self) -> list[str]:
        return [c.name for c in self.columns]


# ---------------------------------------------------------------------------
# 1) Bảng review gốc (đã chuẩn hóa) — đầu ra của TV1, đầu vào của mọi người
# ---------------------------------------------------------------------------
REVIEWS = TableSchema(
    name="reviews",
    desc="Mỗi dòng là một review. Sắp xếp theo (timestamp, review_id).",
    primary_key=("review_id",),
    columns=(
        Column("review_id", "string", desc="Khóa chính"),
        Column("user_id", "string"),
        Column("product_id", "string"),
        Column("timestamp", "datetime64[ns]", desc="Ngày đăng, chuẩn hóa về 00:00 (naive, theo ngày)"),
        Column("rating", "Int8", nullable=True, desc="Số sao 1–5"),
        Column("text", "string", nullable=True, desc="Văn bản gốc, KHÔNG làm sạch"),
        Column("label", "Int8", desc="1 = filtered (nghi giả), 0 = recommended"),
        Column("label_raw", "string", nullable=True, desc="Nhãn gốc trong nguồn (Y/N/YR/NR, -1/1, ...)"),
        Column("dataset", "string", desc="yelpchi | yelpnyc | yelpzip | mock"),
    ),
)

# ---------------------------------------------------------------------------
# 2) Danh sách mốc snapshot — đầu ra của TV1 (drm.snapshot)
# ---------------------------------------------------------------------------
SNAPSHOTS = TableSchema(
    name="snapshots",
    desc="Mỗi dòng là một mốc cắt. Lô chấm điểm = review có timestamp trong (prev_cutoff, cutoff].",
    primary_key=("snapshot_id",),
    columns=(
        Column("snapshot_id", "string"),
        Column("cutoff", "datetime64[ns]", desc="Thời điểm ra quyết định (cuối ngày cutoff)"),
        Column("prev_cutoff", "datetime64[ns]", nullable=True),
        Column("n_observed", "int64", desc="Số review có timestamp <= cutoff"),
        Column("n_batch", "int64", desc="Số review trong lô chấm điểm"),
    ),
)

# ---------------------------------------------------------------------------
# 3) Bảng nhóm ứng viên — đầu ra của TV2 (FP-Growth), dùng bởi TV3, TV4
#    Lưu dạng "dài" (long format) để không phải lưu list trong ô.
# ---------------------------------------------------------------------------
GROUPS = TableSchema(
    name="groups",
    desc="Mỗi dòng là một nhóm ứng viên tìm được tại một snapshot.",
    primary_key=("group_id",),
    columns=(
        Column("group_id", "string"),
        Column("snapshot_id", "string", desc="Nhóm chỉ được tính từ dữ liệu <= cutoff của snapshot này"),
        Column("method", "string", desc="fpgrowth | lsh | synthetic | ..."),
        Column("size", "int64", desc="Số thành viên (user)"),
        Column("support", "int64", desc="Số giao dịch (sản phẩm hoặc sản phẩm–cửa sổ) chung"),
    ),
)

GROUP_MEMBERS = TableSchema(
    name="group_members",
    desc="Quan hệ nhóm – user (long format).",
    primary_key=("group_id", "user_id"),
    columns=(
        Column("group_id", "string"),
        Column("user_id", "string"),
    ),
)

GROUP_PRODUCTS = TableSchema(
    name="group_products",
    desc="Quan hệ nhóm – sản phẩm mà cả nhóm cùng đánh giá (long format).",
    primary_key=("group_id", "product_id"),
    columns=(
        Column("group_id", "string"),
        Column("product_id", "string"),
    ),
)

GROUP_REVIEWS = TableSchema(
    name="group_reviews",
    desc="Quan hệ nhóm – review của thành viên trên sản phẩm chung (để gộp đặc trưng về cấp review).",
    primary_key=("group_id", "review_id"),
    columns=(
        Column("group_id", "string"),
        Column("review_id", "string"),
    ),
)

# ---------------------------------------------------------------------------
# 4) Bảng đặc trưng — mỗi module xuất 1 bảng, khóa (snapshot_id, review_id)
#    Tên cột đặc trưng có tiền tố module: fpg_, pair_, txt_, tmp_, grp_ ...
# ---------------------------------------------------------------------------
FEATURES = TableSchema(
    name="features",
    desc="Đặc trưng cấp review tính tại snapshot. Chỉ chứa review trong lô của snapshot đó.",
    primary_key=("snapshot_id", "review_id"),
    allow_extra=True,
    columns=(
        Column("snapshot_id", "string"),
        Column("review_id", "string"),
    ),
)

ALL_SCHEMAS: dict[str, TableSchema] = {
    s.name: s
    for s in (REVIEWS, SNAPSHOTS, GROUPS, GROUP_MEMBERS, GROUP_PRODUCTS, GROUP_REVIEWS, FEATURES)
}

FEATURE_PREFIXES = {
    "raw_": "TV5 – đặc trưng thô B0",
    "pair_": "TV2 – đồng đánh giá theo cặp (B2)",
    "fpg_": "TV2 – nhóm FP-Growth (B3)",
    "txt_": "TV3 – văn bản cá nhân (TF-IDF, độ dài, ...)",
    "gcs_": "TV3 – tương đồng nội dung nhóm",
    "beh_": "TV4 – hành vi/thời gian cá nhân (B1)",
    "tmp_": "TV4 – burst / GTW / GD / GETF",
    "prd_": "thống kê sản phẩm",
}

# Cột tuyệt đối KHÔNG được xuất hiện trong bảng đặc trưng (chống rò rỉ nhãn)
FORBIDDEN_FEATURE_COLUMNS = {"label", "label_raw"}


class SchemaError(ValueError):
    pass


def coerce(df: pd.DataFrame, schema: TableSchema) -> pd.DataFrame:
    """Ép kiểu các cột theo schema (không đổi thứ tự dòng)."""
    out = df.copy()
    for col in schema.columns:
        if col.name not in out.columns:
            if col.nullable:
                out[col.name] = pd.Series(pd.NA, index=out.index)
            else:
                raise SchemaError(f"[{schema.name}] thiếu cột bắt buộc '{col.name}'")
        if col.dtype.startswith("datetime64"):
            out[col.name] = pd.to_datetime(out[col.name])
        else:
            out[col.name] = out[col.name].astype(col.dtype)
    cols = schema.column_names
    if schema.allow_extra:
        cols = cols + [c for c in out.columns if c not in cols]
    return out[cols]


def validate(df: pd.DataFrame, schema: TableSchema) -> list[str]:
    """Trả về danh sách lỗi (rỗng = hợp lệ)."""
    errors: list[str] = []
    missing = [c for c in schema.column_names if c not in df.columns]
    if missing:
        errors.append(f"thiếu cột {missing}")
        return errors
    extra = [c for c in df.columns if c not in schema.column_names]
    if extra and not schema.allow_extra:
        errors.append(f"thừa cột {extra}")
    for col in schema.columns:
        s = df[col.name]
        if not col.nullable and s.isna().any():
            errors.append(f"cột '{col.name}' có {int(s.isna().sum())} giá trị null")
        if col.dtype.startswith("datetime64") and not pd.api.types.is_datetime64_any_dtype(s):
            errors.append(f"cột '{col.name}' không phải datetime (đang là {s.dtype})")
    if df.duplicated(list(schema.primary_key)).any():
        n = int(df.duplicated(list(schema.primary_key)).sum())
        errors.append(f"khóa chính {schema.primary_key} bị trùng {n} dòng")
    if schema.name == "reviews":
        bad = ~df["label"].isin([0, 1])
        if bad.any():
            errors.append(f"label ngoài {{0,1}}: {int(bad.sum())} dòng")
        r = df["rating"].dropna()
        if len(r) and ((r < 1) | (r > 5)).any():
            errors.append("rating ngoài [1,5]")
    if schema.name == "features":
        leak = FORBIDDEN_FEATURE_COLUMNS & set(df.columns)
        if leak:
            errors.append(f"bảng đặc trưng chứa cột nhãn {sorted(leak)} (rò rỉ nhãn)")
    return errors


def assert_valid(df: pd.DataFrame, schema: TableSchema) -> None:
    errs = validate(df, schema)
    if errs:
        raise SchemaError(f"[{schema.name}] " + "; ".join(errs))
