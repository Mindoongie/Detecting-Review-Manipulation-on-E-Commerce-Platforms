"""Chạy pipeline một lệnh: dữ liệu -> B0, B1, B2, B3 trên Validation (Test giữ nguyên).

    python scripts/run_pipeline.py                                  # mock, configs/pipeline.yaml
    python scripts/run_pipeline.py --source interim --dataset yelpchi
    python scripts/run_pipeline.py --no-cache --skip-invariance
"""
import argparse
import warnings

import _bootstrap  # noqa: F401
import yaml

from drm.config import resolve
from drm.pipeline import run


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/pipeline.yaml")
    ap.add_argument("--source", choices=["mock", "interim"])
    ap.add_argument("--dataset")
    ap.add_argument("--no-cache", action="store_true")
    ap.add_argument("--skip-invariance", action="store_true", help="bỏ kiểm tra bất biến tương lai (nhanh hơn)")
    ap.add_argument("--model", choices=["logistic_regression", "lightgbm"])
    a = ap.parse_args()
    cfg = yaml.safe_load(open(resolve(a.config), encoding="utf-8"))
    if a.source:
        cfg["data"]["source"] = a.source
    if a.dataset:
        cfg["data"]["dataset"] = a.dataset
    if a.no_cache:
        cfg["cache"] = False
    if a.skip_invariance:
        cfg["leakcheck"]["future_invariance"] = False
    if a.model:
        cfg["model"]["types"] = [a.model]
    warnings.filterwarnings("ignore", category=DeprecationWarning)
    run(cfg)


if __name__ == "__main__":
    main()
