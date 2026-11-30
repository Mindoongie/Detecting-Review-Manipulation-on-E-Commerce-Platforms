"""B3 — khai phá nhóm ứng viên theo từng mốc khai phá (bản THAM CHIẾU do TV1 viết để ghép pipeline).

Dùng ĐÚNG định nghĩa giao dịch của TV2 (`rmd.tv2.transactions.build_transactions`) rồi chạy FP-Max
(tập phổ biến tối đại, mlxtend) để mỗi nhóm thật không bị tách thành 2^k tập con.
TV2 sở hữu phần FP-Growth chính thức ở GĐ2; hợp đồng cần giữ:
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

from rmd.tv2.transactions import TxConfig, build_transactions

from ..snapshot import make_cutoffs


@dataclass
class MiningConfig:
    mining_freq: str = "W"         # nên trùng tần suất snapshot để nhóm chấm được chính lô vừa khai phá
    min_size: int = 2
    max_len: int | None = 15
    max_groups: int = 500          # giữ tối đa N nhóm mỗi mốc (theo support giảm dần) để chặn bùng nổ
    min_history_days: int = 60     # bỏ các mốc khai phá quá sớm
    tx: dict = field(default_factory=dict)   # tham số TxConfig của TV2 (mục `mining` trong default.yaml)


def group_id_of(users) -> str:
    return "fpg_" + hashlib.sha1("|".join(sorted(users)).encode()).hexdigest()[:12]


def mine_once(observed: pd.DataFrame, cfg: MiningConfig) -> list[dict]:
    from mlxtend.frequent_patterns import fpmax
    from mlxtend.preprocessing import TransactionEncoder

    with warnings.catch_warnings():   # DeprecationWarning của numpy trong code TV2, không ảnh hưởng kết quả
        warnings.simplefilter("ignore", DeprecationWarning)
        tx = build_transactions(observed, TxConfig.from_dict(cfg.tx))
    itemsets = tx.itemsets()
    if len(itemsets) < tx.stats["min_support"] or not itemsets:
        return []
    te = TransactionEncoder()
    X = pd.DataFrame(te.fit(itemsets).transform(itemsets, sparse=False), columns=te.columns_)
    min_sup = tx.stats["min_support"] / len(itemsets)
    fi = fpmax(X, min_support=min_sup, use_colnames=True, max_len=cfg.max_len)
    fi = fi[fi["itemsets"].apply(len) >= cfg.min_size]
    if fi.empty:
        return []
    fi = fi.assign(_n=(fi["support"] * len(itemsets)).round().astype(int), _len=fi["itemsets"].apply(len))
    fi = fi.sort_values(["_n", "_len"], ascending=[False, False], kind="mergesort")
    fi = fi.head(cfg.max_groups)
    mem = tx.memberships.groupby("tx_id")["user_id"].apply(frozenset)
    tx_prod = tx.transactions.set_index("tx_id")["product_id"]
    out = []
    for users in fi["itemsets"]:
        sup_tx = [t for t, s in mem.items() if users <= s]
        prods = sorted(set(tx_prod.loc[sup_tx]))
        out.append({"group_id": group_id_of(users), "user_ids": sorted(users),
                    "product_ids": prods, "support": len(sup_tx)})
    return out


def mine_group_versions(reviews: pd.DataFrame, cfg: MiningConfig, verbose: bool = False) -> list[dict]:
    r = reviews[["review_id", "user_id", "product_id", "timestamp"]].sort_values("timestamp", kind="mergesort")
    start = r["timestamp"].min() + pd.Timedelta(days=cfg.min_history_days)
    versions: list[dict] = []
    active: dict[str, dict] = {}
    for c in make_cutoffs(r["timestamp"], cfg.mining_freq):
        if c < start:
            continue
        observed = r[r["timestamp"] <= c]
        found = {g["group_id"]: g for g in mine_once(observed, cfg)}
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
        g.append({"group_id": vid, "snapshot_id": v["mined_through"][:10], "method": "fpmax",
                  "size": len(v["user_ids"]), "support": int(v["support"])})
        m += [{"group_id": vid, "user_id": u} for u in v["user_ids"]]
        p += [{"group_id": vid, "product_id": x} for x in v["product_ids"]]
    cols = {"groups": ["group_id", "snapshot_id", "method", "size", "support"],
            "group_members": ["group_id", "user_id"], "group_products": ["group_id", "product_id"]}
    return {k: pd.DataFrame(rows, columns=cols[k]) for k, rows in
            (("groups", g), ("group_members", m), ("group_products", p))}
