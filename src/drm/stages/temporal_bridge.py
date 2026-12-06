"""Cầu nối Python ↔ module Node.js của TV4 (`src/group-temporal.mjs`): burst, GTW, GD, GETF.

Ghi reviews + phiên bản nhóm ra JSONL đúng schema bàn giao của TV4, gọi `node`, đọc
`review_temporal_group_features.csv`, đổi tên cột sang tiền tố `tmp_` và bỏ các cột truy vết.
Không chỉnh sửa code của TV4.
"""
from __future__ import annotations

import json
import shutil
import subprocess
import tempfile
from pathlib import Path

import pandas as pd

from ..config import PROJECT_ROOT

TV4_SCRIPT = PROJECT_ROOT / "src" / "group-temporal.mjs"
TRACE = ["user_id", "product_id", "decision_time", "snapshot_cutoff"]


def node_available() -> bool:
    return shutil.which("node") is not None


def temporal_group_features(reviews: pd.DataFrame, versions: list[dict], config: dict | None = None,
                            workdir: str | Path | None = None, keep_trace: bool = False,
                            timeout: int = 3600, weekly: bool = False) -> pd.DataFrame:
    if not node_available():
        raise RuntimeError("Không tìm thấy Node.js (>= 18) — cần cho module thời gian của TV4.")
    tmp = Path(workdir) if workdir else Path(tempfile.mkdtemp(prefix="tv4_"))
    tmp.mkdir(parents=True, exist_ok=True)
    rv = reviews[["review_id", "user_id", "product_id", "timestamp", "rating"]].copy()
    rv["timestamp"] = pd.to_datetime(rv["timestamp"]).dt.strftime("%Y-%m-%d")
    rv["rating"] = rv["rating"].astype(float)
    with open(tmp / "reviews.jsonl", "w", encoding="utf-8") as f:
        for rec in rv.to_dict("records"):
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    with open(tmp / "groups.jsonl", "w", encoding="utf-8") as f:
        for v in versions:
            f.write(json.dumps({k: v[k] for k in ("group_id", "user_ids", "product_ids", "mined_through")}) + "\n")
    cfg_path = tmp / "config.json"
    cfg_path.write_text(json.dumps(config or {}), encoding="utf-8")
    cutoff = pd.to_datetime(reviews["timestamp"]).max().strftime("%Y-%m-%d")
    if weekly:
        last = pd.to_datetime(reviews["timestamp"]).max()
        cutoff = last.to_period("W").end_time.strftime("%Y-%m-%d") + "T23:59:59.999Z"
    cmd = ["node", str(TV4_SCRIPT), "--input", str(tmp / "reviews.jsonl"), "--groups", str(tmp / "groups.jsonl"),
           "--config", str(cfg_path), "--cutoff", cutoff, "--out", str(tmp / "out")]
    if weekly:
        cmd.append("--weekly")
    p = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", timeout=timeout)
    if p.returncode != 0:
        raise RuntimeError(f"Module TV4 lỗi (exit {p.returncode}): {p.stderr.strip()[:2000]}")
    feats = pd.read_csv(tmp / "out" / "review_temporal_group_features.csv", dtype={"review_id": str})
    if not keep_trace:
        feats = feats.drop(columns=[c for c in TRACE if c in feats.columns])
    feats = feats.rename(columns={c: f"tmp_{c}" for c in feats.columns if c not in ("review_id", *TRACE)})
    if workdir is None:
        shutil.rmtree(tmp, ignore_errors=True)
    return feats
