"""Sinh dữ liệu mock đúng schema vào data/mock/ (kèm snapshots và nhóm thật).

    python scripts/make_mock.py                 # dùng configs/default.yaml
    python scripts/make_mock.py --format csv    # xuất CSV thay vì Parquet
"""
import argparse

import _bootstrap  # noqa: F401
from drm.config import load_config, resolve, set_seed
from drm.io import write_table
from drm.mock import make_mock
from drm.quality import profile, to_markdown
from drm.snapshot import build_snapshots


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--out", default="data/mock")
    ap.add_argument("--format", default=None, choices=["parquet", "csv"])
    a = ap.parse_args()
    cfg = load_config(a.config)
    set_seed(cfg["seed"])
    m = cfg["mock"]
    tables = make_mock(seed=cfg["seed"], **m)
    out = resolve(a.out)
    fmt = a.format or cfg["dataset"]["format"]
    for name, df in tables.items():
        print("ghi", write_table(df, out, name, fmt), df.shape)
    snaps = build_snapshots(tables["reviews"], cfg["snapshot"]["freq"])
    print("ghi", write_table(snaps, out, "snapshots", fmt), snaps.shape)
    (out / "data_quality.md").write_text(to_markdown(profile(tables["reviews"]), "mock"), encoding="utf-8")
    print("báo cáo:", out / "data_quality.md")


if __name__ == "__main__":
    main()
