"""Cơ chế cắt snapshot theo mốc thời gian — chống rò rỉ dữ liệu tương lai.

Giao thức (chốt ở GĐ1):
  * Hệ thống chấm điểm theo LÔ tại các mốc cutoff t_1 < t_2 < ... (cuối mỗi tuần hoặc tháng).
  * Tại mốc t_k, hệ thống được phép "nhìn thấy" mọi review có timestamp <= t_k
    (gọi là tập ĐÃ QUAN SÁT). Không được nhìn bất kỳ review nào có timestamp > t_k.
  * Lô chấm điểm của t_k là các review có timestamp trong (t_{k-1}, t_k].
    Mỗi review được chấm đúng MỘT lần, ở mốc đầu tiên sau khi nó xuất hiện.
  * Đặc trưng của review r trong lô t_k chỉ được tính từ tập đã quan sát tại t_k.
    Vì dữ liệu Yelp chỉ có NGÀY (không có giờ), review cùng lô có thể "thấy" nhau:
    điều này hợp lệ vì quyết định được đưa ra tại cuối kỳ t_k, lúc đó cả lô đã tồn tại.
  * Nhãn (label) KHÔNG nằm trong view quan sát mặc định. Việc dùng nhãn để huấn luyện
    do giao thức chia Train/Val/Test (TV5) quyết định, không do module đặc trưng.

Cách dùng điển hình cho TV2–TV4:

    from drm.snapshot import compute_by_snapshot
    def my_features(snap):            # snap.observed, snap.batch, snap.snapshot_id
        ...                           # chỉ dùng snap.observed để tính thống kê
        return df[["review_id", "tmp_xxx", ...]]
    feats = compute_by_snapshot(reviews, my_features, freq="W")
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Iterator

import numpy as np
import pandas as pd

from .schema import FEATURES, SNAPSHOTS, SchemaError, assert_valid, coerce

LABEL_COLS = ["label", "label_raw"]
_FREQ_ALIAS = {"W": "W-SUN", "M": "ME", "MS": "ME", "D": "D", "Q": "QE"}


class LeakageError(AssertionError):
    pass


@dataclass
class Snapshot:
    snapshot_id: str
    cutoff: pd.Timestamp
    prev_cutoff: pd.Timestamp | None
    observed: pd.DataFrame          # timestamp <= cutoff (không có nhãn nếu drop_labels)
    batch: pd.DataFrame             # prev_cutoff < timestamp <= cutoff

    def __repr__(self) -> str:
        return (f"Snapshot({self.snapshot_id}, observed={len(self.observed)}, "
                f"batch={len(self.batch)})")


def snapshot_id_of(cutoff: pd.Timestamp) -> str:
    return pd.Timestamp(cutoff).strftime("%Y-%m-%d")


def make_cutoffs(timestamps: pd.Series, freq: str = "W") -> pd.DatetimeIndex:
    """Các mốc cuối kỳ phủ toàn bộ khoảng thời gian dữ liệu (mốc cuối >= max timestamp)."""
    ts = pd.to_datetime(timestamps).dt.normalize()
    f = _FREQ_ALIAS.get(freq, freq)
    start, end = ts.min(), ts.max()
    cutoffs = pd.date_range(start=start, end=end + pd.tseries.frequencies.to_offset(f), freq=f)
    cutoffs = cutoffs[cutoffs >= start]
    # giữ đến mốc đầu tiên >= end
    last = np.searchsorted(cutoffs.values, end.to_datetime64(), side="left")
    return cutoffs[: last + 1]


def build_snapshots(reviews: pd.DataFrame, freq: str = "W", drop_empty: bool = True) -> pd.DataFrame:
    """Bảng danh sách snapshot theo schema SNAPSHOTS."""
    ts = pd.to_datetime(reviews["timestamp"]).sort_values().values
    cutoffs = make_cutoffs(reviews["timestamp"], freq)
    n_obs = np.searchsorted(ts, cutoffs.values, side="right")
    prev = np.concatenate([[0], n_obs[:-1]])
    df = pd.DataFrame({
        "snapshot_id": [snapshot_id_of(c) for c in cutoffs],
        "cutoff": cutoffs,
        "prev_cutoff": [pd.NaT] + list(cutoffs[:-1]),
        "n_observed": n_obs.astype("int64"),
        "n_batch": (n_obs - prev).astype("int64"),
    })
    if drop_empty:
        # gộp các kỳ không có review vào kỳ kế tiếp: prev_cutoff = mốc không rỗng trước đó
        df = df[df["n_batch"] > 0].reset_index(drop=True)
        df["prev_cutoff"] = [pd.NaT] + list(df["cutoff"].iloc[:-1])
    df = coerce(df, SNAPSHOTS)
    assert_valid(df, SNAPSHOTS)
    return df


def observed_view(reviews: pd.DataFrame, cutoff, drop_labels: bool = True) -> pd.DataFrame:
    """Những gì hệ thống được phép thấy tại cutoff."""
    cutoff = pd.Timestamp(cutoff)
    out = reviews.loc[pd.to_datetime(reviews["timestamp"]) <= cutoff]
    if drop_labels:
        out = out.drop(columns=[c for c in LABEL_COLS if c in out.columns])
    return out


def batch_view(reviews: pd.DataFrame, cutoff, prev_cutoff=None, drop_labels: bool = True) -> pd.DataFrame:
    ts = pd.to_datetime(reviews["timestamp"])
    m = ts <= pd.Timestamp(cutoff)
    if prev_cutoff is not None and not pd.isna(prev_cutoff):
        m &= ts > pd.Timestamp(prev_cutoff)
    out = reviews.loc[m]
    if drop_labels:
        out = out.drop(columns=[c for c in LABEL_COLS if c in out.columns])
    return out


def iter_snapshots(reviews: pd.DataFrame, freq: str = "W", snapshots: pd.DataFrame | None = None,
                   drop_labels: bool = True, start: str | None = None,
                   end: str | None = None) -> Iterator[Snapshot]:
    """Duyệt tuần tự các snapshot. `start`/`end` lọc theo snapshot_id (để chạy một đoạn)."""
    if snapshots is None:
        snapshots = build_snapshots(reviews, freq)
    reviews = reviews.sort_values(["timestamp", "review_id"], kind="mergesort")
    ts = pd.to_datetime(reviews["timestamp"]).values
    for row in snapshots.itertuples(index=False):
        if start and row.snapshot_id < start:
            continue
        if end and row.snapshot_id > end:
            break
        hi = np.searchsorted(ts, pd.Timestamp(row.cutoff).to_datetime64(), side="right")
        lo = 0 if pd.isna(row.prev_cutoff) else np.searchsorted(
            ts, pd.Timestamp(row.prev_cutoff).to_datetime64(), side="right")
        obs = reviews.iloc[:hi]
        bat = reviews.iloc[lo:hi]
        if drop_labels:
            drop = [c for c in LABEL_COLS if c in reviews.columns]
            obs, bat = obs.drop(columns=drop), bat.drop(columns=drop)
        yield Snapshot(row.snapshot_id, pd.Timestamp(row.cutoff),
                       None if pd.isna(row.prev_cutoff) else pd.Timestamp(row.prev_cutoff),
                       obs, bat)


def check_features_no_future(features: pd.DataFrame, reviews: pd.DataFrame,
                             snapshots: pd.DataFrame) -> None:
    """Kiểm tra bảng đặc trưng tuân thủ giao thức snapshot:
      1) có khóa (snapshot_id, review_id), không trùng, không chứa cột nhãn;
      2) mỗi review nằm đúng trong lô (prev_cutoff, cutoff] của snapshot gắn với nó
         -> không có đặc trưng nào được tính cho review chưa xuất hiện tại mốc đó;
      3) mỗi review được chấm đúng một lần.
    Lưu ý: hàm này kiểm tra cấu trúc; việc hàm tính đặc trưng chỉ đọc `snap.observed`
    được đảm bảo khi dùng compute_by_snapshot (dữ liệu tương lai không được truyền vào).
    """
    try:
        assert_valid(features, FEATURES)
    except SchemaError as e:
        raise LeakageError(str(e)) from e
    m = features[["snapshot_id", "review_id"]].merge(
        reviews[["review_id", "timestamp"]], on="review_id", how="left", indicator=True)
    if (m["_merge"] != "both").any():
        raise LeakageError(f"{int((m['_merge'] != 'both').sum())} review_id không có trong bảng reviews")
    m = m.merge(snapshots[["snapshot_id", "cutoff", "prev_cutoff"]], on="snapshot_id", how="left")
    if m["cutoff"].isna().any():
        raise LeakageError("có snapshot_id không có trong bảng snapshots")
    future = m["timestamp"] > m["cutoff"]
    if future.any():
        ex = m.loc[future].head(3).to_dict("records")
        raise LeakageError(f"{int(future.sum())} dòng đặc trưng cho review xuất hiện SAU cutoff, vd {ex}")
    stale = m["prev_cutoff"].notna() & (m["timestamp"] <= m["prev_cutoff"])
    if stale.any():
        raise LeakageError(f"{int(stale.sum())} review được chấm ở snapshot muộn hơn lô của nó")
    dup = features["review_id"].duplicated()
    if dup.any():
        raise LeakageError(f"{int(dup.sum())} review bị chấm nhiều lần")


def compute_by_snapshot(reviews: pd.DataFrame, fn: Callable[[Snapshot], pd.DataFrame],
                        freq: str = "W", snapshots: pd.DataFrame | None = None,
                        start: str | None = None, end: str | None = None,
                        verbose: bool = False) -> pd.DataFrame:
    """Chạy `fn(snap)` trên từng snapshot, ghép kết quả và kiểm tra rò rỉ.

    `fn` nhận Snapshot (observed không có nhãn) và trả DataFrame có cột review_id
    (chỉ gồm review trong snap.batch) + các cột đặc trưng có tiền tố module.
    """
    if snapshots is None:
        snapshots = build_snapshots(reviews, freq)
    parts = []
    for snap in iter_snapshots(reviews, freq, snapshots, drop_labels=True, start=start, end=end):
        if snap.batch.empty:
            continue
        out = fn(snap)
        if out is None or out.empty:
            continue
        if "review_id" not in out.columns:
            raise SchemaError("fn phải trả về cột review_id")
        out = out.copy()
        out.insert(0, "snapshot_id", snap.snapshot_id)
        parts.append(out)
        if verbose:
            print(snap, "->", out.shape)
    feats = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=["snapshot_id", "review_id"])
    feats = coerce(feats, FEATURES)
    check_features_no_future(feats, reviews, snapshots)
    return feats
