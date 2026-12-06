"""TV2 · GĐ2 — Khai phá nhóm user cùng xuất hiện trong >= min_support giao dịch (B3).

Đầu vào là giao dịch của TV2 (`transactions.build_transactions`): item = user_id, giao dịch = sản phẩm × cửa sổ.
Thuật toán: liệt kê **tập phổ biến đóng** (closed itemset) theo kiểu LCM (Uno et al., 2004), tức là
duyệt sâu với mở rộng bảo toàn tiền tố (ppc-extension) trên danh sách giao dịch (tidset).

Vì sao không dùng FP-Growth / FP-Max của mlxtend (đã đo trên YelpZip, docs/tv2_group_mining.md):
  * FP-Growth liệt kê mọi tập con: một nhóm 18 user sinh ~2^18 tập. Với max_len=3 đã mất > 5 phút.
  * FP-Max với max_len nhỏ CẮT nhóm thật: nhóm 18 user bị thay bằng một tập con 15 user tùy ý.
  * FP-Max chỉ giữ tập tối đại nên mất support của nhóm con: cặp đồng đánh giá 9 giao dịch nằm trong
    nhóm 18 user support 3 sẽ chỉ còn support 3.
LCM nhảy thẳng tới bao đóng nên không liệt kê tập con không đóng. Kết quả là CHÍNH XÁC (không xấp xỉ):
  tập đóng = mọi nhóm mà thêm bất kỳ user nào cũng làm giảm support. Tập tối đại (= FP-Max không giới hạn
  max_len) lấy được bằng cách lọc tập đóng.

Giới hạn tài nguyên: vượt thời gian / RAM / số tập thì DỪNG và báo lỗi (`MiningBudgetExceeded`) thay vì trả về
kết quả cắt dở, vì kết quả cắt theo thời gian sẽ phụ thuộc tốc độ máy và không tái lập được.
"""
from __future__ import annotations

import os
import sys
import time
from dataclasses import dataclass

ITEMSET_KINDS = ("closed", "maximal")


class MiningBudgetExceeded(RuntimeError):
    """Khai phá vượt giới hạn tài nguyên. Cách xử lý: tăng min_support hoặc giảm max_tx_size."""


@dataclass(frozen=True)
class MinerConfig:
    min_support: int = 3            # tuyệt đối: số giao dịch chung tối thiểu
    min_size: int = 2               # số user tối thiểu của một nhóm
    max_len: int | None = 50        # nhóm lớn hơn bị loại khỏi đầu ra và đếm vào stats["n_over_max_len"]
    itemsets: str = "closed"        # closed | maximal
    time_budget_s: float | None = 120.0
    max_rss_mb: float | None = 4096.0
    max_itemsets: int | None = 200_000

    def __post_init__(self):
        if self.itemsets not in ITEMSET_KINDS:
            raise ValueError(f"itemsets phải thuộc {ITEMSET_KINDS}")
        if self.min_support < 1 or self.min_size < 1:
            raise ValueError("min_support và min_size phải >= 1")


def _rss_mb() -> float:
    try:
        import psutil
        return psutil.Process(os.getpid()).memory_info().rss / 2 ** 20
    except ImportError:  # psutil có trong requirements; thiếu thì bỏ qua kiểm RAM
        return 0.0


def mine_itemsets(transactions: list[list[str]], cfg: MinerConfig = MinerConfig()) -> tuple[list[dict], dict]:
    """Trả về (nhóm, stats). Mỗi nhóm: {"items": tuple[str] đã sắp, "tids": tuple[int] đã sắp (chỉ số giao dịch)}.

    Thứ tự đầu ra tất định: support giảm dần, kích thước giảm dần, rồi theo items.
    """
    t0 = time.perf_counter()
    rss0 = _rss_mb()
    s = cfg.min_support
    names = sorted({u for tx in transactions for u in tx})
    code = {u: i for i, u in enumerate(names)}
    tx_items = [frozenset(code[u] for u in tx) for tx in transactions]
    tids_of: list[set] = [set() for _ in names]
    for t, items in enumerate(tx_items):
        for i in items:
            tids_of[i].add(t)

    closed: list[tuple[frozenset, frozenset]] = []
    state = {"nodes": 0, "peak_rss": rss0}

    def check_budget():
        if cfg.time_budget_s is not None and time.perf_counter() - t0 > cfg.time_budget_s:
            raise MiningBudgetExceeded(f"vượt {cfg.time_budget_s}s sau {len(closed):,} tập đóng; "
                                       "hãy tăng min_support hoặc giảm max_tx_size")
        rss = _rss_mb()
        state["peak_rss"] = max(state["peak_rss"], rss)
        if cfg.max_rss_mb is not None and rss > cfg.max_rss_mb:
            raise MiningBudgetExceeded(f"RSS {rss:.0f} MB > {cfg.max_rss_mb} MB")

    def closure(tids: frozenset) -> frozenset:
        it = iter(tids)
        out = set(tx_items[next(it)])
        for t in it:
            out &= tx_items[t]
            if not out:
                break
        return frozenset(out)

    def expand(P: frozenset, tids: frozenset, core: int):
        closed.append((P, tids))
        state["nodes"] += 1
        if cfg.max_itemsets is not None and len(closed) > cfg.max_itemsets:
            raise MiningBudgetExceeded(f"hơn {cfg.max_itemsets:,} tập đóng; hãy tăng min_support")
        if state["nodes"] % 2000 == 0:
            check_budget()
        cand = set().union(*(tx_items[t] for t in tids)) - P
        for e in sorted(c for c in cand if c > core):
            nt = tids & tids_of[e]
            if len(nt) < s:
                continue
            Q = closure(nt)
            if any(x < e and x not in P for x in Q):   # không bảo toàn tiền tố -> đã/ sẽ được sinh ở nhánh khác
                continue
            expand(Q, nt, e)

    old_limit = sys.getrecursionlimit()
    sys.setrecursionlimit(max(old_limit, 10_000))
    try:
        for e in range(len(names)):                     # gốc: tập rỗng (bao đóng rỗng vì giao dịch khác nhau)
            nt = frozenset(tids_of[e])
            if len(nt) < s:
                continue
            Q = closure(nt)
            if any(x < e for x in Q):
                continue
            expand(Q, nt, e)
        check_budget()
    finally:
        sys.setrecursionlimit(old_limit)

    n_closed_all = len(closed)
    big = [c for c in closed if len(c[0]) >= cfg.min_size]
    over = [c for c in big if cfg.max_len is not None and len(c[0]) > cfg.max_len]
    keep = [c for c in big if not (cfg.max_len is not None and len(c[0]) > cfg.max_len)]
    if cfg.itemsets == "maximal":
        keep = _maximal(keep)
    groups = [{"items": tuple(sorted(names[i] for i in P)), "tids": tuple(sorted(T))} for P, T in keep]
    groups.sort(key=lambda g: (-len(g["tids"]), -len(g["items"]), g["items"]))
    stats = {
        "itemsets": cfg.itemsets, "min_support": s, "min_size": cfg.min_size, "max_len": cfg.max_len,
        "n_transactions": len(transactions), "n_items": len(names), "n_closed_all": n_closed_all,
        "n_groups": len(groups), "n_over_max_len": len(over),
        "max_group_size": max((len(g["items"]) for g in groups), default=0),
        "seconds": round(time.perf_counter() - t0, 3),
        "peak_rss_mb": round(state["peak_rss"], 1), "rss_delta_mb": round(state["peak_rss"] - rss0, 1),
    }
    return groups, stats


def _maximal(sets: list[tuple[frozenset, frozenset]]) -> list[tuple[frozenset, frozenset]]:
    """Giữ tập không nằm trọn trong tập khác. Mọi tập phổ biến tối đại đều đóng, nên lọc trên tập đóng là đủ."""
    by_item: dict[int, list[int]] = {}
    for k, (P, _) in enumerate(sets):
        for i in P:
            by_item.setdefault(i, []).append(k)
    out = []
    for k, (P, T) in enumerate(sets):
        first = min(P, key=lambda i: len(by_item[i]))
        if not any(j != k and len(sets[j][0]) > len(P) and P < sets[j][0] for j in by_item[first]):
            out.append((P, T))
    return out
