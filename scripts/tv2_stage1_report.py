"""TV2 · GĐ1 — Số liệu thật cho docs/tv2_transaction_definition.md.

Thống kê bậc User–Product, user ít hoạt động, và quét các phương án giao dịch / trần sản phẩm hot.
Ghi ra reports/tv2_stage1_<dataset>.md.

    python scripts/tv2_stage1_report.py                       # data/interim/<dataset>/reviews.parquet
    python scripts/tv2_stage1_report.py --input outputs/yelpzip_text_stage1/dual_text_corpus.parquet

Bảng đầu vào cần review_id, user_id, product_id và timestamp (hoặc decision_time).
Cột label (1 = bị lọc) là tùy chọn: nếu có thì thêm tỷ lệ bị lọc, chỉ để MÔ TẢ.
Tham số chỉ được chọn theo kích thước dữ liệu và tài nguyên chạy, không theo nhãn.
"""
import argparse
import time

import pandas as pd

import _bootstrap  # noqa: F401
from drm.config import PROJECT_ROOT, load_config, resolve
from rmd.tv2.degree_eda import run_degree_eda
from rmd.tv2.transactions import TxConfig, build_transactions

SWEEP = [("product", None), ("product_window", 28), ("product_window", 14)]
CAPS = [None, 500, 200, 100]


def load(path):
    df = pd.read_parquet(path)
    if "timestamp" not in df.columns:
        df = df.rename(columns={"decision_time": "timestamp"})
    ts = pd.to_datetime(df["timestamp"])
    df["timestamp"] = ts.dt.tz_localize(None) if ts.dt.tz is not None else ts
    if "label" in df.columns and "is_filtered" not in df.columns:
        df["is_filtered"] = df["label"]
    return df


def pct(x):
    return "–" if x is None else f"{100 * x:.2f}%"


def num(x):
    return f"{x:,.0f}" if isinstance(x, (int, float)) and float(x).is_integer() else f"{x:,.2f}"


def table(rows, cols):
    out = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    out += ["| " + " | ".join(str(r[c]) for c in cols) + " |" for r in rows]
    return "\n".join(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--input", default=None)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    cfg = load_config(a.config)
    ds = cfg["dataset"]["name"]
    src = resolve(a.input) if a.input else resolve(cfg["dataset"]["interim_dir"]) / "reviews.parquet"
    df = load(src)
    thr = cfg["eda"]["low_activity_threshold"]
    mining = cfg["mining"]
    has_label = "is_filtered" in df.columns

    eda = run_degree_eda(df, thr)
    us, ps, low = eda["user_summary"], eda["product_summary"], eda["low_activity"]

    md = [f"# TV2 · GĐ1 — Số liệu bậc và giao dịch — {ds}", "",
          f"- Nguồn: `{src.relative_to(PROJECT_ROOT) if src.is_relative_to(PROJECT_ROOT) else src}`",
          f"- {len(df):,} review, {us['n']:,} user, {ps['n']:,} sản phẩm, "
          f"{df['timestamp'].min():%Y-%m-%d} → {df['timestamp'].max():%Y-%m-%d}",
          f"- Nhãn: {'có (chỉ dùng để mô tả)' if has_label else 'không có trong bảng nguồn — các cột tỷ lệ bị lọc để trống'}",
          "- Tính trên **toàn bộ** dữ liệu. Mọi snapshot là tập con theo thời gian, nên kích thước giao dịch, "
          "số cặp và số user đủ điều kiện ở đây là **cận trên** cho mọi mốc cắt.", "",
          "## 1. Phân phối bậc", ""]
    keys = ["mean", "median", "p75", "p90", "p99", "max", "share_deg1", "top1pct_review_share"]
    md.append(table([{"Chỉ số": k, "User": pct(us[k]) if k.startswith("share") or k.startswith("top") else num(us[k]),
                      "Sản phẩm": pct(ps[k]) if k.startswith("share") or k.startswith("top") else num(ps[k])}
                     for k in keys], ["Chỉ số", "User", "Sản phẩm"]))
    md += ["", f"## 2. User ít hoạt động (< {thr} review)", "",
           table([{"Chỉ số": "Số user", "Giá trị": f"{low['n_low_users']:,} / {us['n']:,} ({pct(low['share_low_users'])})"},
                  {"Chỉ số": "Số review của họ", "Giá trị": f"{low['n_reviews_by_low_users']:,} / {len(df):,} "
                                                           f"({pct(low['share_reviews_by_low_users'])})"},
                  {"Chỉ số": "Tỷ lệ bị lọc: ít hoạt động / còn lại",
                   "Giá trị": f"{pct(low.get('filtered_rate_low'))} / {pct(low.get('filtered_rate_other'))}"},
                  {"Chỉ số": "Phần review bị lọc thuộc về họ", "Giá trị": pct(low.get("share_of_filtered_by_low_users"))}],
                 ["Chỉ số", "Giá trị"]), "", "Theo nhóm bậc user:", ""]
    bud = eda["by_user_degree"]
    md.append(table([{"Bậc": r.user_degree, "User": f"{r.n_users:,}", "Review": f"{r.n_reviews:,}",
                      "% review": pct(r.share_reviews),
                      "Tỷ lệ bị lọc": pct(getattr(r, "filtered_rate", None))} for r in bud.itertuples()],
                    ["Bậc", "User", "Review", "% review", "Tỷ lệ bị lọc"]))
    md += ["", "10 sản phẩm nhiều review nhất (số cặp nếu cả lịch sử sản phẩm là một giao dịch):", "",
           table([{"product_id": r.product_id, "Review": f"{r.n_reviews:,}", "% review": pct(r.share_reviews),
                   "Cặp": f"{r.pairs_if_one_tx:,}"} for r in eda["top_products"].itertuples()],
                 ["product_id", "Review", "% review", "Cặp"])]

    rows = []
    for mode, w in SWEEP:
        for cap in CAPS:
            for hs in (["subwindow", "drop"] if cap else ["subwindow"]):
                t0 = time.perf_counter()
                tc = TxConfig(mode=mode, window_days=w or mining["window_days"], min_support=mining["min_support"],
                              max_tx_size=cap, hot_strategy=hs,
                              min_subwindow_days=mining["min_subwindow_days"], origin=mining.get("origin"))
                res = build_transactions(df, tc)
                s = res.stats
                rows.append({"Giao dịch": mode if mode == "product" else f"product × {w}d",
                             "Trần": cap or "∞", "Hot": hs if cap else "–",
                             "Số GD": f"{s['n_tx_raw']:,}", "p99 / max": f"{s['tx_size_raw_p99']:.0f} / {s['tx_size_raw_max']:,}",
                             "Cặp thô": f"{s['pairs_raw']:,}", "GD hot": s["n_hot_tx_raw"],
                             "Review bị bỏ": f"{s['reviews_dropped_hot']:,}", "Cặp sau hot": f"{s['pairs_after_hot']:,}",
                             "GD cuối": f"{s['n_tx_final']:,}", "Max cuối": s["tx_size_final_max"],
                             "User đủ ĐK": f"{s['n_users_eligible']:,} ({pct(s['share_users_eligible'])})",
                             "Coverage UB": pct(s["coverage_ub_reviews"]),
                             **({"Coverage UB (bị lọc)": pct(df["review_id"].isin(res.review_tx["review_id"])
                                                             [df["is_filtered"] == 1].mean())} if has_label else {}),
                             "Giây": f"{time.perf_counter() - t0:.1f}"})
    md += ["", f"## 3–4. Quét định nghĩa giao dịch × trần sản phẩm hot (min_support = {mining['min_support']})", "",
           "`Số GD`, `p99 / max`, `Cặp thô`: trước khi xử lý hot. `User đủ ĐK`: user tham gia khai phá sau cắt tỉa. "
           "`Coverage UB`: cận trên Coverage theo review"
           + (", cột `(bị lọc)` tính riêng trên review bị lọc (chỉ mô tả)." if has_label else "."), "",
           table(rows, list(rows[0].keys())), ""]

    out = resolve(a.out) if a.out else PROJECT_ROOT / "reports" / f"tv2_stage1_{ds}.md"
    out.parent.mkdir(exist_ok=True)
    out.write_text("\n".join(md), encoding="utf-8")
    print("ghi", out)


if __name__ == "__main__":
    main()
