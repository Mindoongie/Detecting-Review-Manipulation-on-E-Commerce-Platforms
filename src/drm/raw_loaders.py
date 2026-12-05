"""Đọc dữ liệu thô các bộ Yelp và chuẩn hóa về schema REVIEWS.

Hỗ trợ 3 định dạng nguồn (tự nhận diện theo file trong thư mục raw):

1) "sqlite" — YelpChi gốc (Mukherjee et al. 2013; Rayana & Akoglu 2015 dùng lại):
       yelpResData.db / yelpHotelData.db, bảng `review` gồm
       date, reviewID, reviewerID, reviewContent, rating, usefulCount, coolCount,
       funnyCount, flagged, restaurantID (hoặc hotelID)
   flagged: Y / YR = bị lọc (label=1); N / NR = recommended (label=0).

2) "metadata" — định dạng Rayana & Akoglu cho YelpNYC / YelpZip (và một số bản YelpChi):
       metadata       : user_id \\t prod_id \\t rating \\t label \\t date   (label -1 = lọc, 1 = recommended)
       reviewContent  : user_id \\t prod_id \\t date \\t text
   Không có review_id gốc -> sinh review_id ổn định từ thứ tự dòng của file metadata.

3) "yelpzip_csv" — bản CSV một file của YelpZip (Rayana & Akoglu 2015) hay gặp trên mạng:
       ,user_id,prod_id,rating,label,date,text,tag      (cột đầu = số thứ tự dòng)
   label -1 / tag "fake" = bị lọc (label=1); label 1 / tag "real" = recommended (label=0).
   Text là bản gốc (chưa làm sạch). review_id = "yelpzip_" + số thứ tự dòng gốc.

4) "csv" — một file CSV bất kỳ, ánh xạ cột qua tham số `columns`.
"""
from __future__ import annotations

import sqlite3
from pathlib import Path

import pandas as pd

from .schema import REVIEWS, assert_valid, coerce

FILTERED_FLAGS = {"Y", "YR"}
RECOMMENDED_FLAGS = {"N", "NR"}


def detect_format(raw_dir: str | Path) -> str:
    raw_dir = Path(raw_dir)
    if list(raw_dir.glob("*.db")) or list(raw_dir.glob("*.sqlite")):
        return "sqlite"
    if (raw_dir / "metadata").exists() or (raw_dir / "metadata.txt").exists():
        return "metadata"
    csvs = sorted(raw_dir.glob("*.csv"))
    if csvs:
        with open(csvs[0], encoding="utf-8-sig", errors="replace") as f:
            header = {c.strip().lower() for c in f.readline().split(",")}
        if {"user_id", "prod_id", "label", "date", "text"} <= header:
            return "yelpzip_csv"
        return "csv"
    raise FileNotFoundError(
        f"Không nhận diện được dữ liệu thô trong {raw_dir}. Xem docs/data.md để biết cần đặt file nào.")


def parse_dates(s: pd.Series) -> pd.Series:
    """Chuẩn hóa ngày về 00:00. Chấp nhận '6/8/2011', '2011-06-08', 'Updated - 6/8/2011'."""
    s = s.astype("string").str.replace(r"(?i)^\s*updated\s*-\s*", "", regex=True).str.strip()
    out = pd.to_datetime(s, errors="coerce", format="mixed")
    return out.dt.tz_localize(None).dt.normalize() if out.dt.tz is not None else out.dt.normalize()


def _finish(df: pd.DataFrame, dataset: str) -> pd.DataFrame:
    df["dataset"] = dataset
    df = df.sort_values(["timestamp", "review_id"], kind="mergesort").reset_index(drop=True)
    df = coerce(df, REVIEWS)
    return df


def load_sqlite(raw_dir: str | Path, dataset: str = "yelpchi") -> pd.DataFrame:
    parts = []
    for db in sorted(list(Path(raw_dir).glob("*.db")) + list(Path(raw_dir).glob("*.sqlite"))):
        con = sqlite3.connect(db)
        try:
            cols = [r[1] for r in con.execute("PRAGMA table_info(review)")]
            if not cols:
                continue
            prod_col = next(c for c in ("restaurantID", "hotelID", "productID") if c in cols)
            df = pd.read_sql_query(
                f"SELECT reviewID, reviewerID, {prod_col} AS productID, date, rating, "
                f"reviewContent, flagged FROM review", con)
        finally:
            con.close()
        df["source_file"] = db.name
        parts.append(df)
    if not parts:
        raise FileNotFoundError(f"Không có bảng `review` trong file .db nào ở {raw_dir}")
    df = pd.concat(parts, ignore_index=True)
    flag = df["flagged"].astype("string").str.strip().str.upper()
    label = pd.Series(pd.NA, index=df.index, dtype="Int8")
    label[flag.isin(FILTERED_FLAGS)] = 1
    label[flag.isin(RECOMMENDED_FLAGS)] = 0
    # Nếu gộp Res + Hotel, thêm tiền tố để product_id không đụng nhau
    prefix = df["source_file"].str.extract(r"yelp(Res|Hotel)", expand=False).fillna("")
    out = pd.DataFrame({
        "review_id": df["reviewID"].astype("string"),
        "user_id": df["reviewerID"].astype("string"),
        "product_id": (prefix.str.lower().where(prefix == "", prefix.str.lower() + "_")
                       + df["productID"].astype("string")),
        "timestamp": parse_dates(df["date"]),
        "rating": pd.to_numeric(df["rating"], errors="coerce").round().astype("Int8"),
        "text": df["reviewContent"].astype("string"),
        "label": label,
        "label_raw": flag,
    })
    return _finish(_drop_unusable(out), dataset)


def load_metadata(raw_dir: str | Path, dataset: str) -> pd.DataFrame:
    raw_dir = Path(raw_dir)
    meta_p = raw_dir / "metadata" if (raw_dir / "metadata").exists() else raw_dir / "metadata.txt"
    meta = pd.read_csv(meta_p, sep="\t", header=None, dtype=str,
                       names=["user_id", "product_id", "rating", "label_raw", "date"])
    meta["review_id"] = [f"{dataset}_{i:07d}" for i in range(len(meta))]
    meta["timestamp"] = parse_dates(meta["date"])
    content_p = next((p for p in (raw_dir / "reviewContent", raw_dir / "reviewContent.txt") if p.exists()), None)
    if content_p is not None:
        rows = []
        with open(content_p, encoding="utf-8", errors="replace") as f:
            for line in f:
                p = line.rstrip("\n").split("\t", 3)
                if len(p) == 4:
                    rows.append(p)
        txt = pd.DataFrame(rows, columns=["user_id", "product_id", "date", "text"])
        txt["timestamp"] = parse_dates(txt["date"])
        # ghép theo (user, product, ngày) + thứ tự xuất hiện để xử lý trường hợp trùng khóa
        for d in (meta, txt):
            d["_k"] = d.groupby(["user_id", "product_id", "timestamp"]).cumcount()
        meta = meta.merge(txt[["user_id", "product_id", "timestamp", "_k", "text"]],
                          on=["user_id", "product_id", "timestamp", "_k"], how="left")
    else:
        meta["text"] = pd.NA
    lab = meta["label_raw"].str.strip()
    out = pd.DataFrame({
        "review_id": meta["review_id"],
        "user_id": meta["user_id"].str.strip(),
        "product_id": meta["product_id"].str.strip(),
        "timestamp": meta["timestamp"],
        "rating": pd.to_numeric(meta["rating"], errors="coerce").round().astype("Int8"),
        "text": meta["text"].astype("string"),
        "label": lab.map({"-1": 1, "1": 0}).astype("Int8"),
        "label_raw": lab,
    })
    return _finish(_drop_unusable(out), dataset)


YELPZIP_LABELS = {"-1": 1, "1": 0}        # -1 = bị lọc (fake), 1 = recommended (real)
YELPZIP_TAGS = {"fake": "-1", "real": "1"}


def load_yelpzip_csv(path: str | Path, dataset: str = "yelpzip") -> pd.DataFrame:
    """Đọc yelpzip.csv. Kiểm tra cột `tag` khớp `label` (nếu có) rồi chuẩn hóa về REVIEWS."""
    df = pd.read_csv(path, dtype=str, encoding="utf-8-sig", keep_default_na=False, na_values=[""])
    # Cột đầu không tên (vd "Unnamed: 0" hoặc "unnamed: 0") là số thứ tự dòng gốc; không có thì dùng thứ tự đọc.
    first = df.columns[0]
    row_no = pd.to_numeric(df[first], errors="coerce") if first.lower().startswith("unnamed") or first == "" else None
    if row_no is None or row_no.isna().any() or row_no.duplicated().any():
        row_no = pd.Series(range(len(df)), index=df.index)
    lab = df["label"].str.strip().str.replace(r"\.0$", "", regex=True)
    if "tag" in df.columns:
        mism = df["tag"].str.strip().str.lower().map(YELPZIP_TAGS).ne(lab) & lab.notna()
        if mism.any():
            raise ValueError(f"{int(mism.sum())} dòng có tag không khớp label trong {path}")
    out = pd.DataFrame({
        "review_id": [f"{dataset}_{int(i):07d}" for i in row_no],
        "user_id": df["user_id"].str.strip(),
        "product_id": df["prod_id"].str.strip(),
        "timestamp": parse_dates(df["date"]),
        "rating": pd.to_numeric(df["rating"], errors="coerce").round().astype("Int8"),
        "text": df["text"].astype("string"),
        "label": lab.map(YELPZIP_LABELS).astype("Int8"),
        "label_raw": lab.astype("string"),
    })
    return _finish(_drop_unusable(out), dataset)


def load_csv(path: str | Path, dataset: str, columns: dict[str, str] | None = None,
             filtered_values=("Y", "YR", "filtered", "fake", "True")) -> pd.DataFrame:
    """columns: ánh xạ {tên_cột_chuẩn: tên_cột_trong_file}.

    filtered_values: các giá trị nhãn coi là "bị lọc". Mặc định KHÔNG gồm "1"/"-1" vì hai quy ước
    ngược nhau (YelpZip: -1 = lọc, 1 = recommended); file dùng số thì phải truyền tường minh.
    """
    df = pd.read_csv(path, dtype=str)
    columns = columns or {}
    get = lambda k: df[columns.get(k, k)] if columns.get(k, k) in df.columns else pd.Series(pd.NA, index=df.index)
    lab = get("label").astype("string").str.strip()
    out = pd.DataFrame({
        "review_id": get("review_id").astype("string"),
        "user_id": get("user_id").astype("string"),
        "product_id": get("product_id").astype("string"),
        "timestamp": parse_dates(get("timestamp")),
        "rating": pd.to_numeric(get("rating"), errors="coerce").round().astype("Int8"),
        "text": get("text").astype("string"),
        "label": lab.isin([str(v) for v in filtered_values]).astype("Int8").where(lab.notna()),
        "label_raw": lab,
    })
    if out["review_id"].isna().all():
        out["review_id"] = [f"{dataset}_{i:07d}" for i in range(len(out))]
    return _finish(_drop_unusable(out), dataset)


DROP_LOG: list[str] = []


def _drop_unusable(df: pd.DataFrame) -> pd.DataFrame:
    """Loại dòng không dùng được (thiếu khóa / ngày / nhãn) và ghi lại lý do."""
    DROP_LOG.clear()
    for col in ("review_id", "user_id", "product_id", "timestamp", "label"):
        bad = df[col].isna()
        if bad.any():
            DROP_LOG.append(f"loại {int(bad.sum())} dòng thiếu {col}")
            df = df.loc[~bad]
    dup = df["review_id"].duplicated(keep="first")
    if dup.any():
        DROP_LOG.append(f"loại {int(dup.sum())} dòng trùng review_id")
        df = df.loc[~dup]
    return df


def load_raw(raw_dir: str | Path, dataset: str, fmt: str | None = None, **kw) -> pd.DataFrame:
    fmt = fmt or detect_format(raw_dir)
    if fmt == "sqlite":
        df = load_sqlite(raw_dir, dataset)
    elif fmt == "metadata":
        df = load_metadata(raw_dir, dataset)
    elif fmt == "yelpzip_csv":
        path = kw.pop("path", None) or sorted(Path(raw_dir).glob("*.csv"))[0]
        df = load_yelpzip_csv(path, dataset)
    elif fmt == "csv":
        path = kw.pop("path", None) or sorted(Path(raw_dir).glob("*.csv"))[0]
        df = load_csv(path, dataset, **kw)
    else:
        raise ValueError(fmt)
    assert_valid(df, REVIEWS)
    return df
