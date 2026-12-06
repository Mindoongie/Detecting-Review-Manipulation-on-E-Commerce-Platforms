"""B3 — khai phá nhóm ứng viên theo từng mốc khai phá.

Giao dịch: `rmd.tv2.transactions.build_transactions` (TV2). Khai phá: `rmd.tv2.mining.mine_itemsets` (TV2,
tập phổ biến đóng kiểu LCM, chính xác, có giới hạn thời gian/RAM; xem docs/tv2_group_mining.md).
Hợp đồng giữ nguyên:
    mine_group_versions(reviews, cfg) -> list[dict(group_id, user_ids, product_ids, mined_through, support)]

Giao thức phiên bản (khớp với module của TV4):
  * Khai phá tại các mốc `mining_freq` (mặc định cuối tháng) trên dữ liệu đã quan sát <= mốc đó.
  * `mined_through` = mốc khai phá. Phiên bản chỉ được dùng cho review có timestamp > mined_through.
  * group_id ổn định theo tập thành viên (băm), nên cùng một nhóm qua các mốc là các phiên bản của nhau.
  * Nhóm có ở mốc trước nhưng không còn ở mốc sau -> xuất phiên bản rỗng (product_ids = []) để "rút".
"""
from __future__ import annotations

import hashlib
import warnings
from dataclasses import dataclass, field

import pandas as pd

from rmd.tv2.mining import MinerConfig, mine_itemsets
from rmd.tv2.transactions import TxConfig, build_transactions

from ..snapshot import make_cutoffs


@dataclass
class MiningConfig:
    mining_freq: str = "W"         # nên trùng tần suất snapshot để nhóm chấm được chính lô vừa khai phá
    min_size: int = 2
    max_len: int | None = 50       # nhóm lớn hơn bị loại (đếm trong stats). LCM không liệt kê tập con nên không cần nhỏ
    max_groups: int = 500          # giữ tối đa N nhóm mỗi mốc (support giảm dần, rồi kích thước giảm dần)
    min_history_days: int = 60     # bỏ các mốc khai phá quá sớm
    itemsets: str = "closed"       # closed (giữ cả nhóm con có support cao hơn) | maximal (= FP-Max không cắt)
    time_budget_s: float | None = 120.0    # mỗi mốc khai phá; vượt thì dừng với MiningBudgetExceeded
    max_rss_mb: float | None = 4096.0
    max_itemsets: int | None = 200_000
    tx: dict = field(default_factory=dict)   # tham số TxConfig của TV2 (mục `mining` trong default.yaml)


def group_id_of(users) -> str:
    return "fpg_" + hashlib.sha1("|".join(sorted(users)).encode()).hexdigest()[:12]


def mine_once(observed: pd.DataFrame, cfg: MiningConfig, stats_out: list | None = None) -> list[dict]:
    with warnings.catch_warnings():   # DeprecationWarning của numpy/pandas về timedelta, không ảnh hưởng kết quả
        warnings.simplefilter("ignore", DeprecationWarning)
        tx = build_transactions(observed, TxConfig.from_dict(cfg.tx))
    mem = tx.memberships.groupby("tx_id")["user_id"].apply(list)
    mcfg = MinerConfig(min_support=tx.stats["min_support"], min_size=cfg.min_size, max_len=cfg.max_len,
                       itemsets=cfg.itemsets, time_budget_s=cfg.time_budget_s, max_rss_mb=cfg.max_rss_mb,
                       max_itemsets=cfg.max_itemsets)
    found, st = mine_itemsets(mem.tolist(), mcfg)
    if stats_out is not None:
        stats_out.append({"n_reviews": int(len(observed)), "n_tx": tx.stats["n_tx_final"], **st,
                          "n_groups_kept": min(len(found), cfg.max_groups)})
    tx_prod = tx.transactions.set_index("tx_id")["product_id"]
    tx_ids = mem.index.to_numpy()
    out = []
    for g in found[:cfg.max_groups]:     # đã sắp: support giảm dần, kích thước giảm dần, rồi theo user
        out.append({"group_id": group_id_of(g["items"]), "user_ids": list(g["items"]),
                    "product_ids": sorted(set(tx_prod.loc[tx_ids[list(g["tids"])]])), "support": len(g["tids"])})
    return out


def mine_group_versions(reviews: pd.DataFrame, cfg: MiningConfig, verbose: bool = False,
                        stats_out: list | None = None) -> list[dict]:
    """stats_out (tùy chọn): nhận một dict thống kê cho mỗi mốc khai phá (thời gian, RAM, số nhóm)."""
    r = reviews[["review_id", "user_id", "product_id", "timestamp"]].sort_values("timestamp", kind="mergesort")
    start = r["timestamp"].min() + pd.Timedelta(days=cfg.min_history_days)
    versions: list[dict] = []
    active: dict[str, dict] = {}
    for c in make_cutoffs(r["timestamp"], cfg.mining_freq):
        if c < start:
            continue
        observed = r[r["timestamp"] <= c]
        found = {g["group_id"]: g for g in mine_once(observed, cfg, stats_out)}
        if stats_out is not None:
            stats_out[-1]["cutoff"] = str(pd.Timestamp(c).date())
        mt = pd.Timestamp(c).strftime("%Y-%m-%dT00:00:00Z")
        for gid, g in found.items():
            prev = active.get(gid)
            if prev is None or prev["product_ids"] != g["product_ids"] or prev["support"] != g["support"]:
                versions.append({**g, "mined_through": mt})
            active[gid] = g
        for gid in [k for k in active if k not in found]:
            versions.append({**active.pop(gid), "product_ids": [], "support": 0, "mined_through": mt})
        if verbose:
            print(f"  khai phá {c.date()}: {len(observed):,} review -> {len(found)} nhóm")
    return versions


def versions_to_tables(versions: list[dict]) -> dict[str, pd.DataFrame]:
    """Chuyển phiên bản nhóm sang schema dài của TV1 (groups, group_members, group_products)."""
    g, m, p = [], [], []
    for v in versions:
        vid = f"{v['group_id']}@{v['mined_through'][:10]}"
        g.append({"group_id": vid, "snapshot_id": v["mined_through"][:10], "method": "lcm_closed",
                  "size": len(v["user_ids"]), "support": int(v["support"])})
        m += [{"group_id": vid, "user_id": u} for u in v["user_ids"]]
        p += [{"group_id": vid, "product_id": x} for x in v["product_ids"]]
    cols = {"groups": ["group_id", "snapshot_id", "method", "size", "support"],
            "group_members": ["group_id", "user_id"], "group_products": ["group_id", "product_id"]}
    return {k: pd.DataFrame(rows, columns=cols[k]) for k, rows in
            (("groups", g), ("group_members", m), ("group_products", p))}
