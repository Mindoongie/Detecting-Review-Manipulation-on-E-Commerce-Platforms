"""Kiểm thử TV2 · GĐ2: bộ khai phá tập đóng/tối đại và quy tắc Jaccard của B2."""
import itertools
import random

import pandas as pd
import pytest

from rmd.tv2.mining import MinerConfig, MiningBudgetExceeded, mine_itemsets


def _brute(transactions, s, kind):
    items = sorted({u for t in transactions for u in t})
    sets = [set(t) for t in transactions]
    sup = {}
    for k in range(2, len(items) + 1):
        for c in itertools.combinations(items, k):
            n = sum(set(c) <= t for t in sets)
            if n >= s:
                sup[frozenset(c)] = n
    if kind == "closed":
        return {x for x, n in sup.items() if not any(x < y and sup[y] == n for y in sup)}
    return {x for x in sup if not any(x < y for y in sup)}


@pytest.mark.parametrize("kind", ["closed", "maximal"])
def test_miner_matches_brute_force(kind):
    rng = random.Random(1)
    for _ in range(150):
        n = rng.randint(3, 9)
        tx = [rng.sample([f"u{i}" for i in range(n)], rng.randint(1, n)) for _ in range(rng.randint(3, 12))]
        s = rng.randint(1, 4)
        groups, stats = mine_itemsets(tx, MinerConfig(min_support=s, itemsets=kind, max_len=None))
        assert {frozenset(g["items"]) for g in groups} == _brute(tx, s, kind)
        for g in groups:
            assert len(g["tids"]) == sum(set(g["items"]) <= set(t) for t in tx)
            assert all(set(g["items"]) <= set(tx[t]) for t in g["tids"])
        assert stats["n_groups"] == len(groups)


def test_large_group_is_not_truncated_and_subgroup_support_kept():
    big = [f"g{i}" for i in range(20)]
    tx = [big + ["x1"], big + ["x2"], big + ["x3"], ["g0", "g1", "y"], ["g0", "g1", "z"], ["a", "b"]]
    closed, _ = mine_itemsets(tx, MinerConfig(min_support=3, itemsets="closed"))
    got = {frozenset(g["items"]): len(g["tids"]) for g in closed}
    assert got == {frozenset(big): 3, frozenset(["g0", "g1"]): 5}      # cả nhóm 20 user lẫn cặp support 5
    maximal, _ = mine_itemsets(tx, MinerConfig(min_support=3, itemsets="maximal"))
    assert [frozenset(g["items"]) for g in maximal] == [frozenset(big)]
    capped, st = mine_itemsets(tx, MinerConfig(min_support=3, max_len=10))
    assert st["n_over_max_len"] == 1 and {frozenset(g["items"]) for g in capped} == {frozenset(["g0", "g1"])}


def test_budget_raises_instead_of_truncating():
    tx = [[f"u{j}" for j in range(i, i + 6)] for i in range(30)] * 3
    with pytest.raises(MiningBudgetExceeded):
        mine_itemsets(tx, MinerConfig(min_support=3, max_itemsets=5))


def test_output_is_deterministic():
    rng = random.Random(7)
    tx = [rng.sample([f"u{i}" for i in range(15)], 6) for _ in range(40)]
    a, _ = mine_itemsets(tx, MinerConfig(min_support=3))
    b, _ = mine_itemsets(list(reversed(tx)), MinerConfig(min_support=3))
    assert [g["items"] for g in a] == [g["items"] for g in b]


def test_pair_jaccard_requires_another_common_product():
    from rmd.tv2.pairs import pair_features
    ts = pd.to_datetime(["2024-01-01"] * 6)
    r = pd.DataFrame({"review_id": list("abcdef"), "user_id": ["u", "v", "s", "t", "s", "t"],
                      "product_id": ["p", "p", "p", "p", "q", "q"], "timestamp": ts})
    f = pair_features(r, "W").set_index("review_id")
    # u, v chỉ chung đúng p (mỗi người 1 review) -> không phải bằng chứng đồng đánh giá
    assert f.loc["a", "pair_n_coreviewers"] == 3 and f.loc["a", "pair_max_jaccard"] == 0
    # s, t cùng review p và q -> common = 2, Jaccard = 2 / 2 = 1
    assert f.loc["c", "pair_max_jaccard"] == 1 and f.loc["c", "pair_n_common_ge2"] == 1
    assert f.loc["c", "pair_max_common_other"] == 1
