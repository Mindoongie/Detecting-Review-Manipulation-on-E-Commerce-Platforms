"""Đọc/ghi bảng trung gian theo schema chung (Parquet mặc định, CSV dự phòng).

Quy ước tên file trong một thư mục dữ liệu (vd data/interim/yelpchi/):
    reviews.parquet, snapshots.parquet,
    groups.parquet, group_members.parquet, group_products.parquet, group_reviews.parquet,
    features_<module>.parquet   (vd features_text.parquet, features_temporal.parquet)
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from .schema import ALL_SCHEMAS, FEATURES, TableSchema, assert_valid, coerce


def _path(data_dir: Path, name: str, fmt: str) -> Path:
    return Path(data_dir) / f"{name}.{fmt}"


def _schema_for(name: str) -> TableSchema:
    return FEATURES if name.startswith("features") else ALL_SCHEMAS[name]


def write_table(df: pd.DataFrame, data_dir: str | Path, name: str, fmt: str = "parquet",
                check: bool = True) -> Path:
    schema = _schema_for(name)
    df = coerce(df, schema)
    if check:
        assert_valid(df, schema)
    data_dir = Path(data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)
    path = _path(data_dir, name, fmt)
    if fmt == "parquet":
        df.to_parquet(path, index=False)
    elif fmt == "csv":
        df.to_csv(path, index=False, encoding="utf-8")
    else:
        raise ValueError(f"định dạng không hỗ trợ: {fmt}")
    return path


def read_table(data_dir: str | Path, name: str, fmt: str | None = None,
               check: bool = True) -> pd.DataFrame:
    data_dir = Path(data_dir)
    if fmt is None:
        fmt = "parquet" if _path(data_dir, name, "parquet").exists() else "csv"
    path = _path(data_dir, name, fmt)
    df = pd.read_parquet(path) if fmt == "parquet" else pd.read_csv(path, encoding="utf-8")
    schema = _schema_for(name)
    df = coerce(df, schema)
    if check:
        assert_valid(df, schema)
    return df
