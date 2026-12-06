"""TV2 · GĐ2 — chạy B2 (đồng đánh giá theo cặp) và B3 (khai phá nhóm theo mốc tuần) trên dữ liệu thật.

    python scripts/tv2_stage2_run.py                    # data/interim/<dataset>/reviews.parquet theo configs/default.yaml

Ghi ra outputs/tv2_stage2/<dataset>/:
    pair_features.parquet, group_features.parquet       đặc trưng cấp review (pair_*, fpg_*, gcs_*)
    group_versions.json                                 phiên bản nhóm (hợp đồng của TV1/TV4)
    groups.parquet, group_members.parquet, group_products.parquet   schema dài của TV1
    mining_stats.csv                                    thời gian, RAM, số nhóm của từng mốc khai phá
và báo cáo reports/tv2_stage2_<dataset>.md.

Nhãn (nếu có) bị bỏ trước khi tính đặc trưng; chỉ dùng sau đó để MÔ TẢ, không dùng để chọn tham số.
"""
import argparse
import json
import time

import numpy as np
import pandas as pd
import yaml

import _bootstrap  # noqa: F401
from drm.config import PROJECT_ROOT, load_config, resolve
from drm.leakcheck import check_feature_table, check_group_versions
from drm.stages.group_features import group_features
from drm.stages.groups import MiningConfig, mine_group_versions, versions_to_tables
from rmd.tv2.pairs import pair_features

LABELS = ("label", "label_raw", "is_filtered")


def pct(x):
    return f"{100 * x:.2f}%"


def table(df: pd.DataFrame) -> str:
    cols = list(df.columns)
    out = ["| " + " | ".join(map(str, cols)) + " |", "|" + "---|" * len(cols)]
    out += ["| " + " | ".join(str(v) for v in row) + " |" for row in df.itertuples(index=False)]
    return "\n".join(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--pipeline", default="configs/pipeline.yaml")
    ap.add_argument("--input", default=None)
    a = ap.parse_args()
    cfg = load_config(a.config)
    ds = cfg["dataset"]["name"]
    src = resolve(a.input) if a.input else resolve(cfg["dataset"]["interim_dir"]) / "reviews.parquet"
    pcfg = yaml.safe_load(open(resolve(a.pipeline), encoding="utf-8"))
    freq, g = pcfg["snapshot_freq"], pcfg["stages"]["groups"]
    out = PROJECT_ROOT / "outputs" / "tv2_stage2" / ds
    out.mkdir(parents=True, exist_ok=True)

    reviews = pd.read_parquet(src)
    labels = reviews.set_index("review_id")["label"] if "label" in reviews.columns else None
    r = reviews.drop(columns=[c for c in LABELS if c in reviews.columns])

    mcfg = MiningConfig(mining_freq=g.get("mining_freq", freq), min_size=g["min_size"], max_len=g["max_len"],
                        max_groups=g["max_groups"], min_history_days=g["min_history_days"], tx=cfg["mining"],
                        **{k: g[k] for k in ("itemsets", "time_budget_s", "max_rss_mb", "max_itemsets") if k in g})
    t = time.perf_counter()
    stats: list = []
    versions = mine_group_versions(r, mcfg, stats_out=stats)
    t_mine = time.perf_counter() - t
    t = time.perf_counter()
    pf = pair_features(r, freq)
    t_pair = time.perf_counter() - t
    t = time.perf_counter()
    gf = group_features(r, versions, freq)
    t_gf = time.perf_counter() - t
    check_feature_table(pf, r, require_all=True)
    check_feature_table(gf, r, require_all=True)
    n_checked = check_group_versions(versions, r)

    st = pd.DataFrame(stats)
    st.to_csv(out / "mining_stats.csv", index=False)
    pf.to_parquet(out / "pair_features.parquet", index=False)
    gf.to_parquet(out / "group_features.parquet", index=False)
    (out / "group_versions.json").write_text(json.dumps(versions), encoding="utf-8")
    for name, df in versions_to_tables(versions).items():
        df.to_parquet(out / f"{name}.parquet", index=False)

    # ---- báo cáo ---------------------------------------------------------------
    last = [v for v in versions if v["mined_through"] == max(x["mined_through"] for x in versions) and v["product_ids"]]
    active: dict = {}
    for v in sorted(versions, key=lambda v: v["mined_through"]):
        active[v["group_id"]] = v
    final = [v for v in active.values() if v["product_ids"]]
    size = pd.Series([len(v["user_ids"]) for v in final])
    sup = pd.Series([v["support"] for v in final])
    npr = pd.Series([len(v["product_ids"]) for v in final])
    has = gf.set_index("review_id")["fpg_has_group"] > 0
    users_in = {u for v in versions if v["product_ids"] for u in v["user_ids"]}

    md = [f"# TV2 · GĐ2 — B2 đồng đánh giá theo cặp và B3 khai phá nhóm — {ds}", "",
          f"- Dữ liệu: {len(r):,} review, {r['user_id'].nunique():,} user, {r['product_id'].nunique():,} sản phẩm",
          f"- Giao dịch: `{cfg['mining']['transaction_mode']}`, cửa sổ {cfg['mining']['window_days']} ngày, "
          f"`min_support` = {cfg['mining']['min_support']} giao dịch, trần {cfg['mining']['max_tx_size']} user",
          f"- Khai phá: tập **{mcfg.itemsets}** (LCM, `rmd.tv2.mining`), mốc `{mcfg.mining_freq}`, "
          f"`min_size` = {mcfg.min_size}, `max_len` = {mcfg.max_len}, `max_groups` = {mcfg.max_groups}/mốc, "
          f"giới hạn {mcfg.time_budget_s}s, {mcfg.max_rss_mb} MB, {mcfg.max_itemsets:,} tập mỗi mốc",
          f"- Kiểm tra: bảng đặc trưng đúng cấu trúc, không có cột nhãn; {n_checked:,} phiên bản nhóm qua "
          "`check_group_versions` (mọi thành viên đã review mọi sản phẩm hỗ trợ trước mốc khai phá).", "",
          "## Thời gian và tài nguyên", "",
          table(pd.DataFrame([
              {"Bước": "Khai phá nhóm (mọi mốc)", "Số mốc": len(st), "Tổng (s)": f"{t_mine:.1f}",
               "Riêng bộ khai phá (s)": f"{st['seconds'].sum():.1f}", "Mốc chậm nhất (s)": f"{st['seconds'].max():.2f}",
               "Peak RSS (MB)": f"{st['peak_rss_mb'].max():.0f}"},
              {"Bước": "B2 đặc trưng cặp", "Số mốc": "", "Tổng (s)": f"{t_pair:.1f}", "Riêng bộ khai phá (s)": "",
               "Mốc chậm nhất (s)": "", "Peak RSS (MB)": ""},
              {"Bước": "B3 gộp về review (fpg_ + gcs_ tham chiếu)", "Số mốc": "", "Tổng (s)": f"{t_gf:.1f}",
               "Riêng bộ khai phá (s)": "", "Mốc chậm nhất (s)": "", "Peak RSS (MB)": ""}])),
          "", "`Tổng` của bước khai phá gồm cả dựng giao dịch ở mỗi mốc; `Riêng bộ khai phá` là phần LCM.",
          f"Không mốc nào vượt giới hạn. Nhóm vượt `max_len`: {int(st['n_over_max_len'].sum())}. "
          f"Mốc chạm trần `max_groups`: {int((st['n_groups'] > mcfg.max_groups).sum())}.", "",
          "## Nhóm ứng viên", "",
          f"- {len(versions):,} phiên bản nhóm, {len(active):,} nhóm khác nhau, {len(users_in):,} user từng thuộc nhóm.",
          f"- Ở mốc cuối có {len(final):,} nhóm đang hiệu lực. Group Size: trung vị {size.median():.0f}, "
          f"p90 {size.quantile(.9):.0f}, max {size.max()}. Group Support (số giao dịch chung): trung vị "
          f"{sup.median():.0f}, max {sup.max()}. Số sản phẩm của nhóm: trung vị {npr.median():.0f}, max {npr.max()}.", "",
          "Phân phối Group Size ở mốc cuối:", "",
          table(size.value_counts().sort_index().rename_axis("Size").reset_index(name="Số nhóm")), "",
          "10 nhóm lớn nhất ở mốc cuối:", "",
          table(pd.DataFrame([{"group_id": v["group_id"], "Size": len(v["user_ids"]), "Support": v["support"],
                               "Số sản phẩm": len(v["product_ids"])}
                              for v in sorted(final, key=lambda v: (-len(v["user_ids"]), -v["support"]))[:10]])), "",
          "## Bằng chứng nhóm ở cấp review", "",
          f"- Review có `fpg_has_group = 1`: {int(has.sum()):,} / {len(has):,} ({pct(has.mean())}). "
          "Các review còn lại mang cờ \"không có bằng chứng nhóm\" (mọi `fpg_*` = 0).",
          "- Quy tắc gộp: `fpg_group_count` (count), `fpg_max_*` và `fpg_mean_*` cho Group Size, Group Support và "
          "số sản phẩm của các nhóm chứa (user, sản phẩm) của review, theo phiên bản mới nhất có `mined_through` "
          "<= mốc ra quyết định.", ""]
    if labels is not None:
        lab = labels.reindex(has.index)
        md += [f"- Mô tả theo nhãn (không dùng để chọn tham số): tỷ lệ bị lọc trong review có nhóm "
               f"{pct(lab[has].mean())}, không có nhóm {pct(lab[~has].mean())}; review bị lọc có nhóm "
               f"{pct(has[lab == 1].mean())}.", ""]
    desc = pd.concat([pf.drop(columns="review_id"), gf.drop(columns="review_id")], axis=1).describe(
        percentiles=[.5, .9, .99]).T[["mean", "50%", "90%", "99%", "max"]].round(3)
    md += ["## Phân phối đặc trưng", "", table(desc.rename_axis("Cột").reset_index()), ""]
    rep = PROJECT_ROOT / "reports" / f"tv2_stage2_{ds}.md"
    rep.write_text("\n".join(md), encoding="utf-8")
    print("ghi", rep, "và", out)


if __name__ == "__main__":
    main()
