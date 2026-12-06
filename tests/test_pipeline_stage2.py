"""Kiểm thử TV1 · GĐ2: kiểm rò rỉ tự động + các stage ghép pipeline."""
import sys
import warnings

import pandas as pd
import pytest

from drm.config import PROJECT_ROOT
from drm.leakcheck import (LeakageError, check_feature_table, check_future_invariance,
                           check_group_versions, check_label_invariance)
from drm.mock import make_mock
from drm.snapshot import make_cutoffs

sys.path.insert(0, str(PROJECT_ROOT))
warnings.filterwarnings("ignore", category=DeprecationWarning)

TX = {"transaction_mode": "product_window", "window_days": 28, "min_support": 3,
      "max_tx_size": 200, "hot_strategy": "subwindow", "min_subwindow_days": 1}


@pytest.fixture(scope="module")
def data():
    m = make_mock(n_users=600, n_products=30, n_reviews=2500, n_groups=4, seed=3,
                  start="2010-01-01", end="2011-06-30")
    return m


@pytest.fixture(scope="module")
def reviews(data):
    return data["reviews"].drop(columns=["label", "label_raw"])


@pytest.fixture(scope="module")
def cutoffs(reviews):
    c = make_cutoffs(reviews["timestamp"], "W")
    return [c[len(c) // 2], c[3 * len(c) // 4]]


# ---------------------------------------------------------------- bộ kiểm rò rỉ phải bắt được lỗi
def _causal(r):
    """Đúng: số review của user tính đến ngày của review (gồm cùng ngày)."""
    r = r.sort_values(["timestamp", "review_id"])
    cnt = r.groupby(["user_id", "timestamp"]).size().groupby(level=0).cumsum()
    return pd.DataFrame({"review_id": r["review_id"].values,
                         "beh_n": cnt.reindex(pd.MultiIndex.from_frame(r[["user_id", "timestamp"]])).values})


def _leaky(r):
    """Sai: tổng số review của user trên TOÀN bộ dữ liệu (đọc tương lai)."""
    return pd.DataFrame({"review_id": r["review_id"].values,
                         "beh_total": r["user_id"].map(r["user_id"].value_counts()).values})


def test_future_invariance_passes_causal(reviews, cutoffs):
    assert check_future_invariance(_causal, reviews, cutoffs, "causal")


def test_future_invariance_catches_leak(reviews, cutoffs):
    with pytest.raises(LeakageError):
        check_future_invariance(_leaky, reviews, cutoffs, "leaky")


def test_label_invariance(data):
    r = data["reviews"]
    assert check_label_invariance(_causal, r, "causal")["label_invariant"]
    reads_label = lambda d: pd.DataFrame({"review_id": d["review_id"], "x": d["label"].astype(float)})
    with pytest.raises(LeakageError):
        check_label_invariance(reads_label, r, "reads_label")


def test_feature_table_structure(data):
    r = data["reviews"]
    ok = pd.DataFrame({"review_id": r["review_id"], "f": 1.0})
    assert check_feature_table(ok, r, require_all=True)["n_features"] == 1
    with pytest.raises(LeakageError):
        check_feature_table(ok.assign(label=0), r)
    early = ok.assign(decision_time=r["timestamp"] - pd.Timedelta(days=2))
    with pytest.raises(LeakageError):
        check_feature_table(early, r)
    with pytest.raises(LeakageError):
        check_feature_table(pd.concat([ok, ok.head(1)]), r)


def test_group_versions_evidence(data):
    r = data["reviews"]
    row = r.iloc[len(r) // 2]
    other = r[(r["product_id"] == row["product_id"]) & (r["timestamp"] <= row["timestamp"])
              & (r["user_id"] != row["user_id"])].iloc[0]
    good = {"group_id": "g", "user_ids": [row["user_id"], other["user_id"]], "product_ids": [row["product_id"]],
            "mined_through": str(row["timestamp"].date())}
    assert check_group_versions([good], r) == 1
    bad = {**good, "mined_through": str((other["timestamp"] - pd.Timedelta(days=1)).date())}
    with pytest.raises(LeakageError):
        check_group_versions([bad], r)


# ---------------------------------------------------------------- các stage tham chiếu
def test_pairs_causal(reviews, cutoffs):
    from drm.stages.pairs import PAIR_COLUMNS, pair_features
    f = pair_features(reviews, "W")
    assert list(f.columns) == ["review_id"] + PAIR_COLUMNS and len(f) == len(reviews)
    check_feature_table(f, reviews, require_all=True)
    check_future_invariance(lambda r: pair_features(r, "W"), reviews, cutoffs, "pairs", full=f)


@pytest.fixture(scope="module")
def mined(reviews):
    from drm.stages.groups import MiningConfig, mine_group_versions
    return mine_group_versions(reviews, MiningConfig(mining_freq="W", min_history_days=30, tx=TX))


def test_groups_versions_valid(reviews, mined):
    assert mined, "phải tìm được ít nhất một nhóm trên mock có cài nhóm"
    assert check_group_versions(mined, reviews) == len(mined)
    keys = {(v["group_id"], v["mined_through"]) for v in mined}
    assert len(keys) == len(mined)


def test_group_features_causal_and_recover(data, reviews, mined, cutoffs):
    from drm.stages.group_features import group_features
    from drm.stages.groups import MiningConfig, mine_group_versions
    f = group_features(reviews, mined, "W")
    check_feature_table(f, reviews, require_all=True)
    planted = set(data["group_reviews"]["review_id"])
    flag = f.set_index("review_id")["fpg_has_group"]
    assert flag.loc[list(planted)].mean() > 0.2                       # tìm lại được một phần nhóm cài
    assert flag.drop(list(planted)).mean() < 0.02                     # ít báo nhầm review thường
    cfg = MiningConfig(mining_freq="W", min_history_days=30, tx=TX)
    check_future_invariance(lambda r: group_features(r, mine_group_versions(r, cfg), "W"),
                            reviews, cutoffs, "group", full=f)


@pytest.mark.skipif(__import__("shutil").which("node") is None, reason="cần Node.js cho module TV4")
def test_temporal_bridge(reviews, mined):
    from drm.stages.temporal_bridge import temporal_group_features
    f = temporal_group_features(reviews, mined)
    assert len(f) == len(reviews) and f["review_id"].isin(reviews["review_id"]).all()
    assert all(c.startswith("tmp_") for c in f.columns if c != "review_id")
    check_feature_table(f, reviews, require_all=True)


def test_temporal_bridge_weekly_same_batch_and_future_invariance(tmp_path):
    from drm.stages.temporal_bridge import temporal_group_features
    r = pd.DataFrame({
        'review_id': ['o', 'a', 'b', 'future'], 'user_id': ['other', 'a', 'b', 'a'],
        'product_id': ['p'] * 4, 'rating': [1, 5, 5, 1],
        'timestamp': pd.to_datetime(['2024-01-01', '2024-01-02', '2024-01-03', '2024-01-08'])})
    versions = [{'group_id': 'g', 'user_ids': ['a', 'b'], 'product_ids': ['p'], 'mined_through': '2024-01-07'}]
    full = temporal_group_features(r, versions, workdir=tmp_path / 'full', weekly=True)
    short = temporal_group_features(r.iloc[:3], versions, workdir=tmp_path / 'short', weekly=True)
    # CSV inference may use int for an all-zero short prefix and float for the full table.
    pd.testing.assert_frame_equal(full.iloc[:3].reset_index(drop=True), short, check_dtype=False)
    assert short.set_index('review_id').loc['a', 'tmp_group_count'] == 1
    assert short.set_index('review_id').loc['b', 'tmp_gd_max'] == 1
    check_feature_table(full, r, require_all=True)
