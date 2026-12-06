"""Pipeline một lệnh (TV1 · GĐ2): raw/mock -> B0, B1, B2, B3 trên Validation.

Các bước:
  1. Nạp dữ liệu qua loader của TV1 (kiểm schema REVIEWS).
  2. Chia Train/Val/Test theo thời gian bằng code TV5, kiểm `verify_no_leakage`.
  3. Tính các bảng đặc trưng trên TOÀN dòng thời gian, mỗi stage chỉ nhận dữ liệu ĐÃ BỎ NHÃN:
       pairs (B2) · groups -> fpg_/gcs_ (B3) · temporal TV4 (B3)
  4. Kiểm rò rỉ: cấu trúc mọi bảng + bất biến tương lai (chạy lại stage trên dữ liệu cắt cụt).
  5. B0/B1 bằng extractor của TV5 (fit TF-IDF chỉ trên Train); B2/B3 = B1 + các bảng trên (ghép theo review_id).
  6. Huấn luyện LR/LightGBM của TV5 trên Train, đánh giá trên Validation. Test không bị chạm.
"""
from __future__ import annotations

import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from .config import PROJECT_ROOT, resolve
from .io import read_table, write_table
from .leakcheck import check_feature_table, check_future_invariance, check_group_versions
from .schema import REVIEWS, assert_valid

# Code của TV5 import theo dạng `src.xxx`, code của TV2/TV3 theo dạng `rmd`, `text_pipeline`
for _p in (str(PROJECT_ROOT), str(PROJECT_ROOT / "src")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

LABELS = ["label", "label_raw"]


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


# --------------------------------------------------------------------------- dữ liệu
def load_reviews(cfg: dict) -> pd.DataFrame:
    d = cfg["data"]
    if d["source"] == "mock":
        from .mock import make_mock
        m = yaml.safe_load(open(resolve(d["mock_config"]), encoding="utf-8"))["mock"]
        df = make_mock(seed=cfg["seed"], **m)["reviews"]
    elif d["source"] == "interim":
        ds_dir = resolve(d["interim_dir"]) / d["dataset"]
        if not any((ds_dir / f"reviews.{e}").exists() for e in ("parquet", "csv")):
            from .raw_loaders import load_raw
            raw = resolve(d["raw_dir"]) / d["dataset"]
            log(f"chưa có {ds_dir}/reviews.*, ingest từ {raw}")
            write_table(load_raw(raw, d["dataset"]), ds_dir, "reviews")
        df = read_table(ds_dir, "reviews")
    else:
        raise ValueError(f"data.source không hợp lệ: {d['source']}")
    assert_valid(df, REVIEWS)
    return df.sort_values(["timestamp", "review_id"], kind="mergesort").reset_index(drop=True)


def _fingerprint(df: pd.DataFrame, extra) -> str:
    h = hashlib.sha1()
    h.update(pd.util.hash_pandas_object(df[["review_id", "user_id", "product_id", "timestamp", "rating"]],
                                        index=False).values.tobytes())
    h.update(pd.util.hash_pandas_object(df["text"].fillna(""), index=False).values.tobytes())
    h.update(json.dumps(extra, sort_keys=True, default=str).encode())
    return h.hexdigest()[:16]


# --------------------------------------------------------------------------- stage
def _stage_fns(cfg: dict):
    """Trả về các hàm stage: f(reviews_không_nhãn) -> DataFrame[review_id, ...]."""
    from .stages.group_features import group_features
    from .stages.groups import MiningConfig, mine_group_versions
    from rmd.tv2.pairs import pair_features
    from .stages.temporal_bridge import temporal_group_features

    freq = cfg["snapshot_freq"]
    st = cfg["stages"]
    g = st["groups"]
    tx = yaml.safe_load(open(resolve(g["tx_config"]), encoding="utf-8"))["mining"]
    opt = {k: g[k] for k in ("itemsets", "time_budget_s", "max_rss_mb", "max_itemsets") if k in g}
    mcfg = MiningConfig(mining_freq=g.get("mining_freq", freq), min_size=g["min_size"], max_len=g["max_len"],
                        max_groups=g["max_groups"], min_history_days=g["min_history_days"], tx=tx, **opt)
    tcfg = json.loads(resolve(st["temporal"]["config"]).read_text(encoding="utf-8-sig"))

    def pairs(r):
        return pair_features(r, freq)

    def groups(r):
        vs = mine_group_versions(r, mcfg)
        return vs, group_features(r, vs, freq)

    def temporal(r, vs):
        weekly = st["temporal"].get("weekly", False)
        if weekly and freq != "W":
            raise ValueError("TV4 weekly mode requires snapshot_freq=W")
        return temporal_group_features(r, vs, tcfg, weekly=weekly)

    return pairs, groups, temporal


def compute_features(reviews: pd.DataFrame, cfg: dict, out_dir: Path) -> tuple[dict, list, dict]:
    nolabel = reviews.drop(columns=[c for c in LABELS if c in reviews.columns])
    pairs, groups, temporal = _stage_fns(cfg)
    st = cfg["stages"]
    key = _fingerprint(nolabel, {"stages": st, "freq": cfg["snapshot_freq"]})
    cache_dir = out_dir / "cache" / key
    tables, timing = {}, {}
    versions: list = []

    def cached(name, fn):
        p = cache_dir / f"{name}.parquet"
        if cfg.get("cache") and p.exists():
            log(f"  {name}: dùng cache {p.parent.name}")
            return pd.read_parquet(p)
        t = time.time()
        df = fn()
        timing[name] = round(time.time() - t, 2)
        log(f"  {name}: {df.shape} trong {timing[name]}s")
        cache_dir.mkdir(parents=True, exist_ok=True)
        df.to_parquet(p, index=False)
        return df

    if st["pairs"]["enabled"]:
        tables["pairs"] = cached("pairs", lambda: pairs(nolabel))
    if st["groups"]["enabled"]:
        vpath = cache_dir / "group_versions.json"
        if cfg.get("cache") and vpath.exists() and (cache_dir / "group.parquet").exists():
            versions = json.loads(vpath.read_text(encoding="utf-8"))
            tables["group"] = pd.read_parquet(cache_dir / "group.parquet")
            log(f"  group: dùng cache ({len(versions)} phiên bản nhóm)")
        else:
            t = time.time()
            versions, tables["group"] = groups(nolabel)
            timing["groups"] = round(time.time() - t, 2)
            log(f"  group: {len(versions)} phiên bản nhóm, {tables['group'].shape} trong {timing['groups']}s")
            cache_dir.mkdir(parents=True, exist_ok=True)
            vpath.write_text(json.dumps(versions), encoding="utf-8")
            tables["group"].to_parquet(cache_dir / "group.parquet", index=False)
    if st["temporal"]["enabled"]:
        tables["temporal"] = cached("temporal", lambda: temporal(nolabel, versions))
    return tables, versions, timing


# --------------------------------------------------------------------------- kiểm rò rỉ
def run_leakchecks(reviews, tables, versions, cfg, split_info) -> dict:
    lc = cfg["leakcheck"]
    report = {"structure": [], "groups_checked": 0, "future_invariance": []}
    for name, df in tables.items():
        report["structure"].append(check_feature_table(df, reviews, name=name, require_all=True))
    if versions:
        report["groups_checked"] = check_group_versions(versions, reviews)
    if not lc.get("future_invariance"):
        return report
    if lc["cutoffs"] == "split":
        cutoffs = [pd.Timestamp(split_info["train_end"]), pd.Timestamp(split_info["val_end"])]
    else:
        cutoffs = [pd.Timestamp(c) for c in lc["cutoffs"]]
    cutoffs = [c.normalize() for c in cutoffs]
    nolabel = reviews.drop(columns=[c for c in LABELS if c in reviews.columns])
    pairs, groups, temporal = _stage_fns(cfg)
    todo = set(lc.get("stages", []))
    if "pairs" in todo and "pairs" in tables:
        report["future_invariance"] += check_future_invariance(pairs, nolabel, cutoffs, "pairs", full=tables["pairs"])
    if "groups" in todo and "group" in tables:
        report["future_invariance"] += check_future_invariance(lambda r: groups(r)[1], nolabel, cutoffs, "group",
                                                               full=tables["group"])
    if "temporal" in todo and "temporal" in tables:
        def temporal_trunc(r):
            vs = [v for v in versions if pd.Timestamp(v["mined_through"]).tz_localize(None) <= r["timestamp"].max()]
            return temporal(r, vs)
        report["future_invariance"] += check_future_invariance(temporal_trunc, nolabel, cutoffs, "temporal",
                                                               full=tables["temporal"])
    return report


# --------------------------------------------------------------------------- mô hình
def _matrix(base: pd.DataFrame, ids: pd.Series, tables: dict, prefixes: list[str]) -> pd.DataFrame:
    out = base.reset_index(drop=True).copy()
    key = pd.DataFrame({"review_id": ids.values})
    for df in tables.values():
        cols = [c for c in df.columns if any(c.startswith(p) for p in prefixes)]
        if cols:
            part = key.merge(df[["review_id"] + cols], on="review_id", how="left", validate="one_to_one")
            assert (part["review_id"].to_numpy() == ids.to_numpy()).all(), "lệch thứ tự review_id khi ghép"
            out[cols] = part[cols].to_numpy(dtype=np.float32)
    return out


def run(cfg: dict) -> dict:
    from src.features.b0_features import extract_b0_features
    from src.features.b1_features import B1FeatureExtractor
    from src.metrics import compare_models, compute_all_metrics
    from src.models.baseline import predict_baseline, train_baseline
    from src.temporal_split import temporal_train_val_test_split, verify_no_leakage

    np.random.seed(cfg["seed"])
    out_dir = resolve(cfg["output_dir"]) / (cfg["data"]["dataset"] if cfg["data"]["source"] == "interim" else "mock")
    out_dir.mkdir(parents=True, exist_ok=True)
    t_all = time.time()

    log("1/6 nạp dữ liệu")
    reviews = load_reviews(cfg)
    log(f"  {len(reviews):,} review, {reviews['user_id'].nunique():,} user, {reviews['product_id'].nunique():,} sản phẩm, "
        f"tỷ lệ bị lọc {reviews['label'].mean():.2%}")

    log("2/6 chia Train/Val/Test theo thời gian (TV5)")
    df = reviews.copy()
    df["label"] = df["label"].astype(int)
    df["rating"] = df["rating"].astype(float)
    df["text"] = df["text"].astype(object).where(df["text"].notna(), "")
    sp = cfg["split"]
    train, val, test, info = temporal_train_val_test_split(
        df, train_ratio=sp["train_ratio"], val_ratio=sp["val_ratio"], test_ratio=sp["test_ratio"],
        snapshot_freq=cfg["snapshot_freq"], align_boundary=sp["align_boundary"])
    if not verify_no_leakage(train, val, test, strict_boundary=sp["align_boundary"]):
        raise RuntimeError("verify_no_leakage thất bại")
    split_info = {"train_end": str(train["timestamp"].max()), "val_start": str(val["timestamp"].min()),
                  "val_end": str(val["timestamp"].max()), "test_start": str(test["timestamp"].min()),
                  "n_train": len(train), "n_val": len(val), "n_test": len(test)}
    log(f"  Train {len(train):,} | Val {len(val):,} | Test {len(test):,} (Test giữ nguyên)")

    log("3/6 tính bảng đặc trưng B2/B3 (dữ liệu đã bỏ nhãn)")
    tables, versions, timing = compute_features(reviews, cfg, out_dir)
    for name, t in tables.items():
        write_table(t.assign(snapshot_id="all"), out_dir / "features", f"features_{name}")
    from .stages.groups import versions_to_tables
    for name, t in versions_to_tables(versions).items():
        t.to_parquet(out_dir / "features" / f"{name}.parquet", index=False)

    log("4/6 kiểm tra rò rỉ tự động")
    t = time.time()
    leak = run_leakchecks(reviews, tables, versions, cfg, split_info)
    timing["leakcheck"] = round(time.time() - t, 2)
    for s in leak["structure"]:
        log(f"  OK cấu trúc {s['table']}: {s['rows']:,} dòng, {s['n_features']} đặc trưng")
    log(f"  OK {leak['groups_checked']} phiên bản nhóm có đủ bằng chứng tại mined_through")
    for s in leak["future_invariance"]:
        log(f"  OK bất biến tương lai {s['stage']} @ {s['cutoff']}: {s['reviews_checked']:,} review")

    log("5/6 trích B0/B1 (TV5) và ghép B2/B3")
    t = time.time()
    tv5 = yaml.safe_load(open(resolve(cfg["model"]["params_from"]), encoding="utf-8"))
    b1c = tv5["features"]["b1"]
    ext = B1FeatureExtractor(tfidf_max_features=b1c["tfidf_max_features"],
                             tfidf_ngram_range=tuple(b1c["tfidf_ngram_range"]), tfidf_min_df=b1c["tfidf_min_df"],
                             tfidf_max_df=b1c["tfidf_max_df"], snapshot_freq=cfg["snapshot_freq"],
                             recent_window_days=b1c["recent_window_days"])
    X = {"B0": (extract_b0_features(train), extract_b0_features(val))}
    X["B1"] = (ext.fit_transform(train), ext.transform(val, history_df=train))
    for lvl, prefixes in cfg["levels"].items():
        X[lvl] = (_matrix(X["B1"][0], train["review_id"], tables, prefixes),
                  _matrix(X["B1"][1], val["review_id"], tables, prefixes))
    timing["b0_b3_matrices"] = round(time.time() - t, 2)

    log("6/6 huấn luyện & đánh giá trên Validation")
    k_values = tv5["metrics"].get("k_values", [100, 500, 1000])
    y_tr, y_va = train["label"].to_numpy(), val["label"].to_numpy()
    results = {}
    for m in cfg["model"]["types"]:
        for lvl, (xtr, xva) in X.items():
            t = time.time()
            model = train_baseline(xtr, y_tr, model_type=m, model_params=tv5["model"].get(m, {}))
            met = compute_all_metrics(y_va, predict_baseline(model, xva), k_values=k_values, tune_threshold=True)
            met["feature_count"] = int(xtr.shape[1])
            met["train_time_sec"] = round(time.time() - t, 2)
            results[f"{lvl}_{m}"] = met
    comp = compare_models(results, primary_metric=tv5["metrics"].get("primary", "average_precision"))
    comp.to_csv(out_dir / "comparison_val.csv")
    cols = [c for c in ["feature_count", "auc_roc", "average_precision", "f1_at_best_threshold",
                        f"precision@{k_values[0]}"] if c in comp.columns]
    print("\n" + comp[cols].round(4).to_string() + "\n")

    coverage = {n: float((t.filter(like="has_group").iloc[:, 0] > 0).mean())
                for n, t in tables.items() if t.filter(like="has_group").shape[1]}
    summary = {"data": cfg["data"], "n_reviews": len(reviews), "split": split_info,
               "n_group_versions": len(versions), "group_coverage_reviews": coverage,
               "timing_sec": {**timing, "total": round(time.time() - t_all, 2)},
               "leakcheck": leak, "results_val": {k: {m: v.get(m) for m in cols} for k, v in results.items()}}
    (out_dir / "run_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False, default=str),
                                              encoding="utf-8")
    log(f"xong trong {summary['timing_sec']['total']}s -> {out_dir}")
    return summary
