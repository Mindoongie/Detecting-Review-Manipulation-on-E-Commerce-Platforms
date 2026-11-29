"""Kiểm tra chất lượng bảng reviews và xuất báo cáo Markdown."""
from __future__ import annotations

import pandas as pd

REQUIRED = ["review_id", "user_id", "product_id", "timestamp", "text", "label"]


def profile(df: pd.DataFrame) -> dict:
    n = len(df)
    txt = df["text"].astype("string")
    txt_len = txt.str.len()
    upr = df.groupby("user_id").size()
    ppr = df.groupby("product_id").size()
    dup_text = txt.notna() & txt.str.strip().ne("") & txt.duplicated(keep=False)
    dup_upd = df.duplicated(["user_id", "product_id", "timestamp"], keep=False)
    by_year = df.groupby(df["timestamp"].dt.year)["label"].agg(["size", "mean"])
    return {
        "n_reviews": n,
        "n_users": int(df["user_id"].nunique()),
        "n_products": int(df["product_id"].nunique()),
        "date_min": df["timestamp"].min(),
        "date_max": df["timestamp"].max(),
        "fields_present": {c: (c in df.columns and df[c].notna().any()) for c in REQUIRED},
        "null_rate": {c: float(df[c].isna().mean()) for c in df.columns},
        "label_counts": df["label"].value_counts(dropna=False).to_dict(),
        "filtered_rate": float(df["label"].mean()),
        "label_raw_counts": df["label_raw"].value_counts(dropna=False).to_dict(),
        "empty_text": int((txt.isna() | txt.str.strip().eq("")).sum()),
        "text_len_median": float(txt_len.median()) if n else 0.0,
        "dup_text_rows": int(dup_text.sum()),
        "dup_user_product_date": int(dup_upd.sum()),
        "users_lt3_share": float((upr < 3).mean()),
        "reviews_by_users_lt3_share": float(df["user_id"].map(upr).lt(3).mean()),
        "user_deg_median": float(upr.median()),
        "user_deg_max": int(upr.max()),
        "product_deg_median": float(ppr.median()),
        "product_deg_max": int(ppr.max()),
        "rating_counts": df["rating"].value_counts(dropna=False).sort_index().to_dict(),
        "by_year": by_year,
    }


def to_markdown(p: dict, title: str) -> str:
    ok = lambda b: "✅" if b else "❌"
    lines = [f"# Báo cáo kiểm tra dữ liệu thô — {title}", "",
             "## Tổng quan", "",
             f"| Chỉ số | Giá trị |", "|---|---|",
             f"| Số review | {p['n_reviews']:,} |",
             f"| Số user | {p['n_users']:,} |",
             f"| Số sản phẩm | {p['n_products']:,} |",
             f"| Khoảng thời gian | {p['date_min']:%Y-%m-%d} → {p['date_max']:%Y-%m-%d} |",
             f"| Tỷ lệ bị lọc (label=1) | {p['filtered_rate']:.2%} |",
             f"| Review text rỗng | {p['empty_text']:,} |",
             f"| Độ dài text trung vị (ký tự) | {p['text_len_median']:.0f} |",
             f"| Dòng có text trùng hoàn toàn | {p['dup_text_rows']:,} |",
             f"| Dòng trùng (user, product, ngày) | {p['dup_user_product_date']:,} |",
             f"| % user có < 3 review | {p['users_lt3_share']:.2%} |",
             f"| % review do user < 3 review viết | {p['reviews_by_users_lt3_share']:.2%} |",
             f"| Bậc user: trung vị / max | {p['user_deg_median']:.0f} / {p['user_deg_max']:,} |",
             f"| Bậc sản phẩm: trung vị / max | {p['product_deg_median']:.0f} / {p['product_deg_max']:,} |",
             "", "## Trường bắt buộc", "", "| Trường | Có | Tỷ lệ null |", "|---|---|---|"]
    for c, present in p["fields_present"].items():
        lines.append(f"| `{c}` | {ok(present)} | {p['null_rate'].get(c, 1.0):.2%} |")
    lines += ["", "## Nhãn gốc", "", "| label_raw | Số dòng |", "|---|---|"]
    lines += [f"| {k} | {v:,} |" for k, v in p["label_raw_counts"].items()]
    lines += ["", "## Phân bố số sao", "", "| rating | Số dòng |", "|---|---|"]
    lines += [f"| {k} | {v:,} |" for k, v in p["rating_counts"].items()]
    lines += ["", "## Theo năm", "", "| Năm | Số review | Tỷ lệ bị lọc |", "|---|---|---|"]
    lines += [f"| {y} | {int(r['size']):,} | {r['mean']:.2%} |" for y, r in p["by_year"].iterrows()]
    return "\n".join(lines) + "\n"
