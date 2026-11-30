"""Đọc raw data -> chuẩn hóa về schema -> ghi reviews + snapshots + báo cáo chất lượng.

    python scripts/ingest_raw.py                                   # theo configs/default.yaml
    python scripts/ingest_raw.py --dataset yelpnyc --raw data/raw/yelpnyc
"""
import argparse
from pathlib import Path

import _bootstrap  # noqa: F401
from drm.config import PROJECT_ROOT, load_config, resolve
from drm.io import write_table
from drm.quality import profile, to_markdown
from drm.raw_loaders import DROP_LOG, detect_format, load_raw
from drm.snapshot import build_snapshots


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--dataset", default=None)
    ap.add_argument("--raw", default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--freq", default=None)
    a = ap.parse_args()
    cfg = load_config(a.config)
    ds = a.dataset or cfg["dataset"]["name"]
    raw = resolve(a.raw or cfg["dataset"]["raw_dir"])
    out = resolve(a.out or cfg["dataset"]["interim_dir"])
    fmt = cfg["dataset"]["format"]
    print(f"[{ds}] định dạng nguồn: {detect_format(raw)} ({raw})")
    df = load_raw(raw, ds)
    for msg in DROP_LOG:
        print("  -", msg)
    print("ghi", write_table(df, out, "reviews", fmt), df.shape)
    snaps = build_snapshots(df, a.freq or cfg["snapshot"]["freq"])
    print("ghi", write_table(snaps, out, "snapshots", fmt), snaps.shape)
    rep_dir = PROJECT_ROOT / "reports"
    rep_dir.mkdir(exist_ok=True)
    md = to_markdown(profile(df), ds)
    if DROP_LOG:
        md += "\n## Dòng bị loại khi chuẩn hóa\n\n" + "\n".join(f"- {m}" for m in DROP_LOG) + "\n"
    p = rep_dir / f"data_quality_{ds}.md"
    p.write_text(md, encoding="utf-8")
    print("báo cáo:", p)


if __name__ == "__main__":
    main()
