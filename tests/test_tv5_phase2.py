"""TV5 (Chi) — Unit tests cho Giai đoạn 2: Synthetic Collusion Injection & group recovery."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from src.synthetic_injection import (  # noqa: E402
    InjectionConfig,
    candidate_groups_from_versions,
    inject_collusion,
    match_groups,
    top_k_recovery,
)


def _base_frames(n_users: int = 60, n_products: int = 12, seed: int = 11):
    rng = np.random.RandomState(seed)
    users = [f"u_{i:03d}" for i in range(n_users)]
    products = [f"p_{i:02d}" for i in range(n_products)]
    rows = []
    # 5 review lịch sử / user trong Train (tài khoản cũ).
    for i, u in enumerate(users):
        for k in range(5):
            p = products[(i * 3 + k) % n_products]
            rows.append({
                "review_id": f"tr_{i:03d}_{k}",
                "user_id": u,
                "product_id": p,
                "rating": int(rng.choice([2, 3, 4, 5])),
                "text": "We had a normal meal here with friends.",
                "timestamp": pd.Timestamp("2020-01-01") + pd.Timedelta(days=int(rng.randint(0, 20))),
                "label": 0,
            })
    train = pd.DataFrame(rows)

    # Validation: các review nền rải trong 3 tháng.
    rows = []
    for i in range(300):
        u = users[int(rng.randint(n_users))]
        p = products[int(rng.randint(n_products))]
        rows.append({
            "review_id": f"va_{i:04d}",
            "user_id": u,
            "product_id": p,
            "rating": int(rng.choice([1, 2, 3, 4, 5])),
            "text": "A normal review written by a regular customer.",
            "timestamp": pd.Timestamp("2020-02-01") + pd.Timedelta(days=int(rng.randint(0, 90))),
            "label": int(rng.rand() < 0.1),
            "snapshot_cutoff": pd.NaT,
            "split": "val",
        })
    val = pd.DataFrame(rows)
    val["snapshot_cutoff"] = val["timestamp"]
    return train, val


def _cfg(**overrides) -> InjectionConfig:
    base = dict(
        n_collusion_groups=4,
        n_control_groups=2,
        group_size=(5, 6),
        n_products_per_group=(3, 4),
        participation=(0.60, 0.80),
        campaign_days=(7, 14),
        control_days=(3, 5),
        window_start_fraction=0.10,
        window_end_fraction=0.60,
        min_user_history=3,
        min_product_reviews=3,
        attack_ratio=0.50,
        duplicate_text_prob=0.25,
        seed=7,
    )
    base.update(overrides)
    return InjectionConfig(**base)


def test_injection_contract_and_no_leakage():
    train, val = _base_frames()
    train_before, val_before = train.copy(), val.copy()
    res = inject_collusion(train, val, _cfg())

    assert len(res.injected) > 0
    assert res.metadata["n_collusion_groups"] >= 2
    assert res.metadata["n_control_groups"] >= 1
    for col in ["review_id", "user_id", "product_id", "rating", "text", "timestamp", "label"]:
        assert col in res.injected.columns
    assert res.injected["review_id"].is_unique
    assert set(res.injected["review_id"]).isdisjoint(set(train["review_id"]))
    assert set(res.injected["review_id"]).isdisjoint(set(val["review_id"]))

    # Không sửa dữ liệu gốc.
    pd.testing.assert_frame_equal(train, train_before)
    pd.testing.assert_frame_equal(val, val_before)

    # Thời gian chỉ nằm trong Validation, sau Train.
    assert res.target["timestamp"].min() > train["timestamp"].max()
    assert res.target["timestamp"].max() <= val["timestamp"].max()
    assert (res.injected["timestamp"] > train["timestamp"].max()).all()

    # Tài khoản cũ có lịch sử thật trong Train.
    hist = train.groupby("user_id").size()
    assert set(res.injected["user_id"]) <= set(hist.index)
    assert (res.injected["user_id"].map(hist) >= 3).all()

    # Không tạo trùng cặp user–product hoặc trùng review_id.
    assert not res.injected.duplicated(["user_id", "product_id"]).any()

    # Cờ đánh giá trên bản sao Validation: chỉ review bơm mới có cờ synthetic.
    syn_flag = res.target["is_synthetic"].eq(True)
    coll_flag = res.target["is_collusion"].eq(True)
    ctrl_flag = res.target["is_control"].eq(True)
    assert int(syn_flag.sum()) == len(res.injected)
    assert int(coll_flag.sum()) == res.metadata["n_collusion_reviews"]
    assert int(ctrl_flag.sum()) == res.metadata["n_control_reviews"]
    assert not (coll_flag & ctrl_flag).any()

    # Ground truth nhất quán.
    assert set(res.group_members["user_id"]) == set(res.injected["user_id"])
    assert set(res.group_reviews["review_id"]) == set(res.injected["review_id"])
    for gid, g in res.groups.set_index("group_id").iterrows():
        n_members = int((res.group_members["group_id"] == gid).sum())
        n_reviews = int((res.group_reviews["group_id"] == gid).sum())
        assert int(g["size"]) == n_members
        assert n_reviews > 0
        if g["method"] in ("synthetic_attack", "synthetic_promotion"):
            assert n_reviews < n_members * int(g["support"])


def test_injection_is_deterministic_with_seed():
    train, val = _base_frames(seed=31)
    cfg = _cfg(seed=123)
    a = inject_collusion(train, val, cfg)
    b = inject_collusion(train, val, cfg)
    pd.testing.assert_frame_equal(a.injected, b.injected)
    pd.testing.assert_frame_equal(a.groups, b.groups)
    pd.testing.assert_frame_equal(a.group_members, b.group_members)
    assert a.metadata == b.metadata


def test_injection_attack_promotion_control_labels_and_ratings():
    train, val = _base_frames()
    res = inject_collusion(train, val, _cfg(attack_ratio=0.5, seed=3))
    meta = res.group_meta.set_index("group_id")
    inj = res.injected.set_index("review_id")
    for rid, row in inj.iterrows():
        kind = meta.loc[row["synthetic_group_id"], "kind"]
        if kind == "attack":
            assert row["rating"] <= 2
            assert row["label"] == 1
        elif kind == "promotion":
            assert row["rating"] >= 4
            assert row["label"] == 1
        else:
            assert row["label"] == 0
    assert res.injected["text"].str.len().gt(0).all()


def test_partial_participation_and_scattered_timestamps():
    train, val = _base_frames(seed=21)
    res = inject_collusion(train, val, _cfg(seed=9))
    for gid, g in res.groups.set_index("group_id").iterrows():
        if g["method"] == "synthetic_control":
            continue
        members = set(res.group_members.loc[res.group_members["group_id"] == gid, "user_id"])
        n_products = int(g["support"])
        n_reviews = int((res.group_reviews["group_id"] == gid).sum())
        assert n_reviews < len(members) * n_products
        days = res.injected.loc[
            res.injected["synthetic_group_id"] == gid, "timestamp"
        ].dt.normalize().nunique()
        assert days >= 1


def test_match_groups_one_to_one_jaccard_and_member_pr():
    groups = pd.DataFrame({
        "group_id": ["g1", "g2", "g3"],
        "snapshot_id": ["truth"] * 3,
        "method": ["synthetic_attack"] * 3,
        "size": [3, 3, 2],
        "support": [2, 2, 1],
    })
    members = pd.DataFrame({
        "group_id": ["g1", "g1", "g1", "g2", "g2", "g2", "g3", "g3"],
        "user_id": ["a", "b", "c", "d", "e", "f", "g", "h"],
    })
    candidates = [
        {"group_id": "c1", "user_ids": {"a", "b", "c"}, "product_ids": {"p1"}, "support": 5, "mined_through": pd.Timestamp("2020-03-01")},
        {"group_id": "c2", "user_ids": {"d", "e"}, "product_ids": {"p2"}, "support": 4, "mined_through": pd.Timestamp("2020-03-01")},
        {"group_id": "c3", "user_ids": {"g", "h"}, "product_ids": {"p3"}, "support": 3, "mined_through": pd.Timestamp("2020-03-01")},
        {"group_id": "c4", "user_ids": {"x", "y"}, "product_ids": {"p4"}, "support": 9, "mined_through": pd.Timestamp("2020-03-01")},
    ]
    rec = match_groups(groups, members, candidates, tau=0.5)
    assert rec["n_gt"] == 3
    assert rec["n_matched"] == 3
    assert rec["candidate_recall"] == 1.0
    by_gt = {m["gt_group_id"]: m for m in rec["matches"]}
    assert by_gt["g1"]["candidate_group_id"] == "c1"
    assert by_gt["g2"]["candidate_group_id"] == "c2"
    assert by_gt["g3"]["candidate_group_id"] == "c3"
    assert by_gt["g2"]["member_precision"] == pytest.approx(2 / 2)
    assert by_gt["g2"]["member_recall"] == pytest.approx(2 / 3)
    assert by_gt["g1"]["jaccard"] == pytest.approx(1.0)

    topk = top_k_recovery(groups, members, candidates, k_values=[1, 2, 4], tau=0.5)
    # Top-1 theo support là c4 (không khớp), nên chưa phục hồi nhóm nào.
    assert topk["top_1"] == 0.0
    assert topk["top_4"] == 1.0


def test_candidate_versions_dedupe_and_drop_empty():
    versions = [
        {"group_id": "fpg_a", "user_ids": ["u1", "u2"], "product_ids": ["p1"], "support": 2,
         "mined_through": "2020-01-01T00:00:00Z"},
        {"group_id": "fpg_a", "user_ids": ["u1", "u2"], "product_ids": ["p1", "p2"], "support": 3,
         "mined_through": "2020-02-01T00:00:00Z"},
        {"group_id": "fpg_b", "user_ids": ["u3", "u4"], "product_ids": [], "support": 0,
         "mined_through": "2020-02-01T00:00:00Z"},
    ]
    cands = candidate_groups_from_versions(versions)
    assert len(cands) == 1
    assert cands[0]["group_id"] == "fpg_a"
    assert cands[0]["support"] == 3
    assert cands[0]["product_ids"] == {"p1", "p2"}


def test_injection_config_validation():
    cfg = InjectionConfig.from_dict({
        "group_size": [3, 5],
        "participation": [0.5, 0.9],
        "n_collusion_groups": 2,
    })
    assert cfg.group_size == (3, 5)
    assert cfg.participation == (0.5, 0.9)
    with pytest.raises(ValueError):
        InjectionConfig.from_dict({"khong_ton_tai": 1})
