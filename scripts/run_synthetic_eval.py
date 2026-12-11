"""TV5 (Chi) — Giai đoạn 2: Synthetic Collusion Injection + B2/B3 trên Validation.

Quy trình:
  1. Nạp dữ liệu nền (YelpZip interim hoặc mock), chia Train/Val/Test theo thời gian.
  2. Bơm nhóm cấu kết + đợt tăng hợp lệ vào Validation (không sửa Train/Test).
  3. Tính đặc trưng B2/B3 bằng các stage chuẩn của pipeline TV1–TV4.
  4. Trích B0/B1 của TV5 trên Train, ghép B2/B3, huấn luyện LR/LightGBM.
  5. Đánh giá hai lớp:
       - Review-level: trộn nhãn proxy Yelp + nhãn synthetic.
       - Synthetic-only: review cấu kết bơm = positive; review nền + control = negative.
  6. Đánh giá phục hồi nhóm bằng Jaccard 1–1, Candidate Recall, Top-K, P/R thành viên.

Ví dụ:
    python scripts/run_synthetic_eval.py --source interim --dataset yelpzip \
        --tv5-config config/config_yelpzip.yaml --model logistic_regression
    python scripts/run_synthetic_eval.py --source mock --mock-reviews 10000 \
        --model logistic_regression
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

from drm.config import resolve  # noqa: E402
from drm.io import write_table  # noqa: E402
from drm.pipeline import compute_features, load_reviews, run_leakchecks  # noqa: E402
from drm.stages.groups import versions_to_tables  # noqa: E402
from src.features.b0_features import extract_b0_features  # noqa: E402
from src.features.b1_features import B1FeatureExtractor  # noqa: E402
from src.metrics import compare_models, compute_all_metrics  # noqa: E402
from src.models.baseline import predict_baseline, train_baseline  # noqa: E402
from src.synthetic_injection import (  # noqa: E402
    GROUND_TRUTH_COLUMNS,
    InjectionConfig,
    candidate_groups_from_versions,
    inject_collusion,
    match_groups,
    top_k_recovery,
)
from src.temporal_split import (  # noqa: E402
    assign_snapshot_cutoff,
    temporal_train_val_test_split,
    verify_no_leakage,
)


def _load_yaml(path: str | Path) -> dict:
    with open(resolve(path), encoding="utf-8") as f:
        return yaml.safe_load(f)


def _json_default(value):
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, (pd.Timestamp,)):
        return str(value)
    if isinstance(value, Path):
        return str(value)
    return str(value)


def _write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False,
                               default=_json_default), encoding="utf-8")


def _matrix(base: pd.DataFrame, ids: pd.Series, tables: dict, prefixes: list[str]) -> pd.DataFrame:
    """Ghép các cột đặc trưng B2/B3 vào ma trận B1 theo đúng thứ tự review_id."""
    out = base.reset_index(drop=True).copy()
    key = pd.DataFrame({"review_id": ids.values})
    for df in tables.values():
        cols = [c for c in df.columns if any(c.startswith(p) for p in prefixes)]
        if not cols:
            continue
        part = key.merge(df[["review_id"] + cols], on="review_id", how="left", validate="one_to_one")
        if not (part["review_id"].to_numpy() == ids.to_numpy()).all():
            raise RuntimeError("lệch thứ tự review_id khi ghép đặc trưng B2/B3")
        out[cols] = part[cols].to_numpy(dtype=np.float32)
    return out


def _load_reviews(cfg: dict, source: str, mock_reviews: int) -> pd.DataFrame:
    if source == "mock":
        from src.data_loader import generate_mock_data
        return generate_mock_data(
            n_reviews=mock_reviews,
            fake_ratio=0.13,
            seed=int(cfg.get("seed", 42)),
        )
    return load_reviews(cfg)


def _print_title(text: str) -> None:
    print("\n" + "=" * 78)
    print(f"  {text}")
    print("=" * 78)


def run(args) -> dict:
    t_all = time.time()
    pipeline_cfg = _load_yaml(args.config)
    source = args.source or pipeline_cfg["data"]["source"]
    dataset = args.dataset or ("mock" if source == "mock" else pipeline_cfg["data"]["dataset"])
    pipeline_cfg["data"]["source"] = source
    pipeline_cfg["data"]["dataset"] = dataset
    pipeline_cfg["cache"] = not args.no_cache
    pipeline_cfg["leakcheck"]["future_invariance"] = bool(args.leakcheck)

    tv5_path = args.tv5_config
    if not tv5_path:
        tv5_path = ("config/config_yelpzip.yaml" if source == "interim" and dataset == "yelpzip"
                    else "config/config.yaml")
    tv5_cfg = _load_yaml(tv5_path)
    syn_cfg = _load_yaml(args.synthetic_config)
    injection_raw = dict(syn_cfg.get("injection", {}))
    injection_raw.setdefault("seed", int(syn_cfg.get("seed", 2026)))
    injection_cfg = InjectionConfig.from_dict(injection_raw)
    eval_cfg = syn_cfg.get("evaluation", {})
    tau = float(eval_cfg.get("tau", 0.5))
    top_k = list(eval_cfg.get("top_k", [10, 20, 50]))
    k_values = list(tv5_cfg.get("metrics", {}).get("k_values", [100, 500, 1000]))

    if args.model and args.model != "all":
        model_types = [args.model]
    else:
        model_types = list(tv5_cfg.get("model", {}).get("types", ["logistic_regression"]))

    out_dir = resolve(args.output_dir) / dataset
    out_dir.mkdir(parents=True, exist_ok=True)

    _print_title("TV5 · GĐ2 — SYNTHETIC COLLUSION INJECTION")
    print(f"  Nguồn dữ liệu : {source}/{dataset}")
    print(f"  TV5 config    : {tv5_path}")
    print(f"  Synthetic cfg : {args.synthetic_config}")
    print(f"  Seed          : {injection_cfg.seed}")
    print(f"  Model         : {', '.join(model_types)}")

    # 1) Nạp + chia tập -----------------------------------------------------
    _print_title("1/6 NẠP DỮ LIỆU VÀ CHIA TRAIN/VAL/TEST")
    reviews = _load_reviews(pipeline_cfg, source, args.mock_reviews)
    reviews = reviews.sort_values(["timestamp", "review_id"], kind="mergesort").reset_index(drop=True)
    sp = pipeline_cfg["split"]
    train, val, test, split_info = temporal_train_val_test_split(
        reviews,
        train_ratio=sp["train_ratio"],
        val_ratio=sp["val_ratio"],
        test_ratio=sp["test_ratio"],
        snapshot_freq=pipeline_cfg["snapshot_freq"],
        align_boundary=sp["align_boundary"],
    )
    if not verify_no_leakage(train, val, test, strict_boundary=sp["align_boundary"]):
        raise RuntimeError("verify_no_leakage thất bại trước khi bơm synthetic.")
    print(f"  Train {len(train):,} | Val {len(val):,} | Test {len(test):,} (Test giữ nguyên)")
    print(f"  Val: {split_info['val_start'].date()} → {split_info['val_end'].date()}")

    # 2) Bơm synthetic vào Validation --------------------------------------
    _print_title("2/6 BƠM SYNTHETIC VÀO VALIDATION")
    t0 = time.time()
    injected = inject_collusion(train, val, injection_cfg)
    print(f"  Đã bơm {injected.metadata['n_injected']:,} review "
          f"({injected.metadata['n_collusion_groups']} nhóm cấu kết, "
          f"{injected.metadata['n_control_groups']} nhóm đối chứng)")
    print(f"  Collusion {injected.metadata['n_collusion_reviews']:,} review | "
          f"Control {injected.metadata['n_control_reviews']:,} review")
    print(f"  Thời gian bơm: {time.time() - t0:.2f}s")
    val_aug = injected.target
    if val_aug["timestamp"].min() <= train["timestamp"].max():
        raise RuntimeError("Review bơm lấn sang Train — vi phạm giao thức.")
    if val_aug["timestamp"].max() > val["timestamp"].max():
        raise RuntimeError("Review bơm vượt quá cuối Validation — vi phạm giao thức.")
    if "snapshot_cutoff" in val_aug.columns:
        missing = val_aug["snapshot_cutoff"].isna()
        if missing.any():
            val_aug.loc[missing, "snapshot_cutoff"] = assign_snapshot_cutoff(
                val_aug.loc[missing, "timestamp"], freq=pipeline_cfg["snapshot_freq"]
            ).to_numpy()

    # Lưu ground truth TRƯỚC khi tính đặc trưng; chỉ dùng để đánh giá.
    gt_dir = out_dir / "ground_truth"
    gt_dir.mkdir(parents=True, exist_ok=True)
    injected.injected.to_csv(out_dir / "synthetic_reviews.csv", index=False)
    for name, df in injected.ground_truth().items():
        df.to_csv(gt_dir / f"{name}.csv", index=False)
    _write_json(gt_dir / "metadata.json", injected.metadata)

    # 3) Đặc trưng B2/B3 ----------------------------------------------------
    _print_title("3/6 TÍNH ĐẶC TRƯNG B2/B3 (DỮ LIỆU KHÔNG NHÃN)")
    reviews_aug = pd.concat([train, val_aug], ignore_index=True, sort=False)
    reviews_aug = reviews_aug.sort_values(["timestamp", "review_id"], kind="mergesort").reset_index(drop=True)
    # Tuyệt đối không để cờ ground truth lọt vào input của stage đặc trưng.
    reviews_for_features = reviews_aug.drop(
        columns=[c for c in GROUND_TRUTH_COLUMNS if c in reviews_aug.columns]
    )
    t0 = time.time()
    tables, versions, timing = compute_features(reviews_for_features, pipeline_cfg, out_dir)
    print(f"  Bảng đặc trưng: {', '.join(tables)} | {len(versions)} phiên bản nhóm "
          f"| {time.time() - t0:.1f}s")
    features_dir = out_dir / "features"
    features_dir.mkdir(parents=True, exist_ok=True)
    for name, df in tables.items():
        write_table(df.assign(snapshot_id="all"), features_dir, f"features_{name}")
    for name, df in versions_to_tables(versions).items():
        df.to_parquet(features_dir / f"{name}.parquet", index=False)

    if args.leakcheck:
        _print_title("3b/6 KIỂM TRA RÒ RỈ TỰ ĐỘNG")
        leak = run_leakchecks(reviews_for_features, tables, versions, pipeline_cfg, split_info)
        _write_json(out_dir / "leakcheck.json", leak)
        print(f"  Cấu trúc: {len(leak['structure'])} bảng | "
              f"{leak['groups_checked']} phiên bản nhóm | "
              f"{len(leak['future_invariance'])} kiểm tra bất biến")
    else:
        leak = None
        print("  (bỏ qua kiểm rò rỉ tự động; thêm --leakcheck để chạy)")

    # 4) B0/B1/B2/B3 -------------------------------------------------------
    _print_title("4/6 TRÍCH B0/B1 VÀ GHÉP B2/B3")
    t0 = time.time()
    b1c = tv5_cfg["features"]["b1"]
    extractor = B1FeatureExtractor(
        tfidf_max_features=b1c["tfidf_max_features"],
        tfidf_ngram_range=tuple(b1c["tfidf_ngram_range"]),
        tfidf_min_df=b1c["tfidf_min_df"],
        tfidf_max_df=b1c["tfidf_max_df"],
        snapshot_freq=pipeline_cfg["snapshot_freq"],
        recent_window_days=b1c.get("recent_window_days", 7),
    )
    X: dict[str, tuple[pd.DataFrame, pd.DataFrame]] = {}
    X["B0"] = (extract_b0_features(train), extract_b0_features(val_aug))
    X["B1"] = (extractor.fit_transform(train), extractor.transform(val_aug, history_df=train))
    for level, prefixes in pipeline_cfg["levels"].items():
        X[level] = (
            _matrix(X["B1"][0], train["review_id"], tables, prefixes),
            _matrix(X["B1"][1], val_aug["review_id"], tables, prefixes),
        )
    print(f"  Ma trận: " + " | ".join(f"{k}={v[0].shape[1]} cột" for k, v in X.items()))
    print(f"  Thời gian: {time.time() - t0:.1f}s")

    # 5) Huấn luyện + đánh giá ---------------------------------------------
    _print_title("5/6 HUẤN LUYỆN VÀ ĐÁNH GIÁ TRÊN VALIDATION")
    y_mixed = val_aug["label"].astype(int).to_numpy()
    injected_mask = val_aug["is_synthetic"].eq(True).to_numpy()
    syn_mask = val_aug["is_collusion"].eq(True).to_numpy()
    # Synthetic-only: collusion = 1; review nền + control (đợt tăng hợp lệ) = 0.
    y_syn = syn_mask.astype(int)
    if injected_mask.sum() != len(injected.injected):
        raise RuntimeError("Số review synthetic trong Validation không khớp metadata.")
    mixed_results: dict[str, dict] = {}
    syn_results: dict[str, dict] = {}
    models_dir = out_dir / "models"
    models_dir.mkdir(parents=True, exist_ok=True)
    print(f"  Synthetic-only: {int(syn_mask.sum()):,} positive | "
          f"{int((~syn_mask).sum()):,} negative (nền + control)")
    score_cols = [c for c in [
        "review_id", "user_id", "product_id", "timestamp", "label",
        "synthetic_group_id", "synthetic_kind", "is_synthetic", "is_control", "is_collusion",
    ] if c in val_aug.columns]
    scores_df = val_aug[score_cols].copy()
    for mtype in model_types:
        for level, (x_tr, x_va) in X.items():
            run_label = f"{level}_{mtype}"
            t0 = time.time()
            model = train_baseline(
                x_tr, train["label"].astype(int).to_numpy(),
                model_type=mtype,
                model_params=tv5_cfg.get("model", {}).get(mtype, {}),
                save_path=models_dir / f"{run_label}.joblib",
            )
            prob = predict_baseline(model, x_va)
            scores_df[f"score_{run_label}"] = np.asarray(prob, dtype=float)
            met = compute_all_metrics(y_mixed, prob, k_values=k_values, tune_threshold=True)
            met["feature_count"] = int(x_tr.shape[1])
            met["train_time_sec"] = round(time.time() - t0, 3)
            mixed_results[run_label] = met

            smet = compute_all_metrics(y_syn, prob, k_values=k_values, tune_threshold=True)
            best_t = float(met.get("best_threshold", 0.5))
            smet["threshold_from_mixed"] = best_t
            smet["recall_at_mixed_threshold"] = float((prob[syn_mask] >= best_t).mean()) if syn_mask.any() else 0.0
            smet["mean_score_injected"] = float(prob[syn_mask].mean()) if syn_mask.any() else 0.0
            smet["mean_score_base"] = float(prob[~syn_mask].mean()) if (~syn_mask).any() else 0.0
            smet["feature_count"] = int(x_tr.shape[1])
            smet["train_time_sec"] = met["train_time_sec"]
            syn_results[run_label] = smet
            print(f"  {run_label:<34} mixed_AP={met['average_precision']:.4f} "
                  f"synthetic_AP={smet['average_precision']:.4f} "
                  f"recall@mixed_t={smet['recall_at_mixed_threshold']:.3f}")

    mixed_df = compare_models(mixed_results, primary_metric="average_precision")
    syn_df = compare_models(syn_results, primary_metric="average_precision")
    mixed_df.to_csv(out_dir / "comparison_val.csv")
    syn_df.to_csv(out_dir / "synthetic_detection.csv")
    scores_df.to_csv(out_dir / "scores_val.csv", index=False)

    # 6) Phục hồi nhóm ------------------------------------------------------
    _print_title("6/6 ĐÁNH GIÁ PHỤC HỒI NHÓM BẰNG JACCARD 1–1")
    candidates = candidate_groups_from_versions(versions)
    gt_groups = injected.groups[injected.groups["method"].isin(["synthetic_attack", "synthetic_promotion"])]
    control_groups = injected.groups[injected.groups["method"] == "synthetic_control"]
    recovery = match_groups(gt_groups, injected.group_members, candidates, tau=tau)
    recovery["top_k"] = top_k_recovery(gt_groups, injected.group_members, candidates, k_values=top_k, tau=tau)
    recovery["control"] = match_groups(control_groups, injected.group_members, candidates, tau=tau)
    _write_json(out_dir / "group_recovery.json", recovery)
    print(f"  Candidate groups       : {recovery['n_candidates']:,}")
    print(f"  Ground-truth groups    : {recovery['n_gt']:,}")
    print(f"  Candidate Recall       : {recovery['candidate_recall']:.3f}")
    print(f"  Mean member P / R      : {recovery['mean_member_precision']:.3f} / "
          f"{recovery['mean_member_recall']:.3f}")
    print(f"  Top-K recovery         : " + ", ".join(f"{k}={v:.3f}" for k, v in recovery["top_k"].items()))
    print(f"  Control matched        : {recovery['control']['n_matched']}/{recovery['control']['n_gt']} "
          f"(đối chứng bị gắn nhóm)")

    summary = {
        "source": source,
        "dataset": dataset,
        "seed": injection_cfg.seed,
        "injection": injected.metadata,
        "split": {k: str(v) for k, v in split_info.items()},
        "n_reviews_aug": int(len(reviews_aug)),
        "n_group_versions": int(len(versions)),
        "group_recovery": recovery,
        "mixed_metrics": {k: {m: v.get(m) for m in
                             ("feature_count", "auc_roc", "average_precision", "f1_binary",
                              "f1_at_best_threshold", "best_threshold", "train_time_sec")}
                          for k, v in mixed_results.items()},
        "synthetic_metrics": {k: {m: v.get(m) for m in
                                  ("auc_roc", "average_precision", "f1_binary", "best_threshold",
                                   "recall_at_mixed_threshold", "mean_score_injected",
                                   "mean_score_base", "feature_count")}
                              for k, v in syn_results.items()},
        "timing_sec": {**timing, "total": round(time.time() - t_all, 2)},
    }
    if leak is not None:
        summary["leakcheck"] = leak
    _write_json(out_dir / "run_summary.json", summary)
    _write_report(out_dir / "report.md", summary, mixed_df, syn_df)
    print(f"\n  Đã lưu kết quả → {out_dir}")
    print(f"  Tổng thời gian: {summary['timing_sec']['total']}s")
    return summary


def _write_report(path: Path, summary: dict, mixed: pd.DataFrame, syn: pd.DataFrame) -> None:
    inj = summary["injection"]
    rec = summary["group_recovery"]
    lines = [
        "# TV5 (Chi) — Giai đoạn 2: Synthetic Collusion Injection",
        "",
        f"- Nguồn: `{summary['source']}/{summary['dataset']}`",
        f"- Seed injection: `{summary['seed']}`",
        f"- Review bơm: **{inj['n_injected']:,}** "
        f"({inj['n_collusion_groups']} nhóm cấu kết, {inj['n_control_groups']} nhóm đối chứng)",
        f"- Thời gian Val: {inj['target_start']} → {inj['target_end']}",
        "",
        "## 1. Review-level (Validation, trộn nhãn proxy + synthetic)",
        "",
        "| Model | Features | AUC | AP | F1@best |",
        "|---|---:|---:|---:|---:|",
    ]
    for name, row in mixed.iterrows():
        lines.append(
            f"| {name} | {int(row.get('feature_count', 0))} | "
            f"{row.get('auc_roc', float('nan')):.4f} | "
            f"{row.get('average_precision', float('nan')):.4f} | "
            f"{row.get('f1_at_best_threshold', float('nan')):.4f} |"
        )
    lines += [
        "",
        "## 2. Synthetic-only detection (cấu kết=1; nền + control=0)",
        "",
        "| Model | AUC | AP | Recall@threshold-mixed | Score TB injected | Score TB nền |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for name, row in syn.iterrows():
        lines.append(
            f"| {name} | {row.get('auc_roc', float('nan')):.4f} | "
            f"{row.get('average_precision', float('nan')):.4f} | "
            f"{row.get('recall_at_mixed_threshold', float('nan')):.4f} | "
            f"{row.get('mean_score_injected', float('nan')):.4f} | "
            f"{row.get('mean_score_base', float('nan')):.4f} |"
        )
    lines += [
        "",
        "## 3. Phục hồi nhóm (Jaccard thành viên, ghép 1–1)",
        "",
        f"- τ = **{rec['tau']}**",
        f"- Candidate groups: **{rec['n_candidates']:,}**",
        f"- Ground-truth groups: **{rec['n_gt']}**",
        f"- Candidate Recall: **{rec['candidate_recall']:.3f}**",
        f"- Member Precision / Recall (trung bình các nhóm khớp): "
        f"**{rec['mean_member_precision']:.3f} / {rec['mean_member_recall']:.3f}**",
        f"- Top-K recovery: " + ", ".join(f"`{k}`={v:.3f}" for k, v in rec["top_k"].items()),
        f"- Nhóm đối chứng bị gắn candidate: "
        f"**{rec['control']['n_matched']}/{rec['control']['n_gt']}**",
        "",
        "## 4. Ghi chú",
        "",
        "- Ground truth chỉ dùng để đánh giá; pipeline đặc trưng chỉ nhận bảng review đã bỏ nhãn.",
        "- Review synthetic nằm trong Validation; Train và Test không bị sửa.",
        "- Đây là kết quả chạy thử Giai đoạn 2, chưa phải kết quả Test cuối (Giai đoạn 4).",
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    ap = argparse.ArgumentParser(description="TV5 GĐ2: Synthetic Injection + B2/B3 Validation")
    ap.add_argument("--config", default="configs/pipeline.yaml", help="config pipeline TV1")
    ap.add_argument("--tv5-config", default=None,
                    help="config TV5 (mặc định config/config_yelpzip.yaml nếu interim/yelpzip, "
                         "ngược lại config/config.yaml)")
    ap.add_argument("--synthetic-config", default="configs/synthetic.yaml")
    ap.add_argument("--source", choices=["interim", "mock"], default=None)
    ap.add_argument("--dataset", default=None)
    ap.add_argument("--mock-reviews", type=int, default=10000)
    ap.add_argument("--model", choices=["all", "logistic_regression", "lightgbm"], default="all")
    ap.add_argument("--output-dir", default="outputs/synthetic")
    ap.add_argument("--no-cache", action="store_true")
    ap.add_argument("--leakcheck", action="store_true", help="chạy kiểm rò rỉ bất biến tương lai (chậm)")
    args = ap.parse_args()
    warnings.filterwarnings("ignore", category=DeprecationWarning)
    warnings.filterwarnings("ignore", category=FutureWarning)
    return run(args)


if __name__ == "__main__":
    main()
