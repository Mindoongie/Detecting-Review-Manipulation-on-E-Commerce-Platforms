"""B3 — gộp bằng chứng nhóm về cấp review: thành viên nhóm (fpg_) và tương đồng nội dung nhóm (gcs_).

Phần GCS là bản THAM CHIẾU (TV3 sở hữu MinHash/LSH + GCS chính thức ở GĐ2). Văn bản được làm sạch bằng
`text_pipeline.preprocess.clean_text` của TV3 (giữ từ phủ định), vector hóa bằng HashingVectorizer:
không cần fit nên không thể rò rỉ thống kê từ Val/Test.

Quy tắc gắn nhóm (giao thức chấm theo lô, docs/snapshot.md): review r = (u, p, t) thuộc lô có mốc cutoff T_k
(thời điểm ra quyết định). r được gắn nhóm G khi phiên bản mới nhất của G có mined_through <= T_k chứa u
trong thành viên và p trong sản phẩm hỗ trợ. Phiên bản khai phá tại đúng T_k chỉ dùng dữ liệu <= T_k nên
được phép chấm chính lô k (khác module TV4 dùng mined_through < t, xem docs/pipeline.md).
Review không gắn nhóm nào: các đặc trưng = 0 và `fpg_has_group = 0` (cờ "không có bằng chứng nhóm").
"""
from __future__ import annotations

import bisect
from collections import defaultdict

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import HashingVectorizer

from text_pipeline.preprocess import clean_text

from ..snapshot import make_cutoffs

# Gộp nhóm về cấp review (TV2): count + max + mean của Group Size, Group Support, số sản phẩm của nhóm.
FPG_COLUMNS = ["fpg_has_group", "fpg_group_count",
               "fpg_max_size", "fpg_mean_size", "fpg_max_support", "fpg_mean_support",
               "fpg_max_n_products", "fpg_mean_n_products"]
GCS_COLUMNS = ["gcs_max_group_sim", "gcs_mean_group_sim", "gcs_max_sim_to_members", "gcs_n_member_reviews"]


def _ts(s) -> pd.Timestamp:
    return pd.Timestamp(s).tz_localize(None) if pd.Timestamp(s).tzinfo else pd.Timestamp(s)


def text_matrix(texts: pd.Series):
    hv = HashingVectorizer(ngram_range=(1, 2), n_features=2 ** 18, alternate_sign=False, norm="l2")
    return hv.transform([clean_text(t) if isinstance(t, str) else "" for t in texts]).tocsr()


def group_features(reviews: pd.DataFrame, versions: list[dict], freq: str = "W") -> pd.DataFrame:
    r = reviews[["review_id", "user_id", "product_id", "timestamp", "text"]].sort_values(
        ["timestamp", "review_id"], kind="mergesort").reset_index(drop=True)
    r["timestamp"] = pd.to_datetime(r["timestamp"])
    out = pd.DataFrame(0.0, index=r.index, columns=FPG_COLUMNS + GCS_COLUMNS, dtype=np.float32)
    out.insert(0, "review_id", r["review_id"].values)
    if not versions:
        return out

    # phiên bản theo group_id, sắp theo mined_through
    by_gid: dict[str, list] = defaultdict(list)
    for v in versions:
        by_gid[v["group_id"]].append((_ts(v["mined_through"]), v))
    for gid in by_gid:
        by_gid[gid].sort(key=lambda x: x[0])
    user_gids: dict[str, set] = defaultdict(set)
    for gid, vs in by_gid.items():
        for _, v in vs:
            for u in v["user_ids"]:
                user_gids[u].add(gid)

    X = text_matrix(r["text"])
    up_rows: dict[tuple, list[int]] = defaultdict(list)       # (user, product) -> chỉ số review
    for i, (u, p) in enumerate(zip(r["user_id"], r["product_id"])):
        up_rows[(u, p)].append(i)
    ts = r["timestamp"].values
    cutoffs = make_cutoffs(r["timestamp"], freq)
    decision = cutoffs.values[np.searchsorted(cutoffs.values, ts, side="left")]   # mốc T_k của lô chứa review
    gcs_cache: dict[tuple, float] = {}

    def group_sim(gid, mt, v):
        """GCS của phiên bản nhóm: TB cosine giữa review của các thành viên khác nhau trên cùng sản phẩm hỗ trợ,
        chỉ dùng review có timestamp <= mined_through."""
        key = (gid, mt)
        if key not in gcs_cache:
            sims = []
            for p in v["product_ids"]:
                idx = [j for u in v["user_ids"] for j in up_rows.get((u, p), []) if ts[j] <= np.datetime64(mt)]
                if len(idx) >= 2:
                    S = (X[idx] @ X[idx].T).toarray()
                    iu = np.triu_indices(len(idx), 1)
                    sims.append(S[iu].mean())
            gcs_cache[key] = float(np.mean(sims)) if sims else 0.0
        return gcs_cache[key]

    for i in range(len(r)):
        u, p, t = r.at[i, "user_id"], r.at[i, "product_id"], pd.Timestamp(decision[i])
        assigned = []
        for gid in user_gids.get(u, ()):
            vs = by_gid[gid]
            k = bisect.bisect_right([m for m, _ in vs], t) - 1     # mined_through <= T_k
            if k < 0:
                continue
            mt, v = vs[k]
            if p in v["product_ids"]:
                assigned.append((gid, mt, v))
        if not assigned:
            continue
        sims = [group_sim(gid, mt, v) for gid, mt, v in assigned]
        # tương đồng giữa review này và review của các thành viên khác trên cùng sản phẩm, đã quan sát <= T_k
        others = sorted({j for _, _, v in assigned for w in v["user_ids"] if w != u
                         for j in up_rows.get((w, p), []) if ts[j] <= decision[i] and j != i})
        max_to = float((X[others] @ X[i].T).max()) if others else 0.0
        size = [len(v["user_ids"]) for *_, v in assigned]
        sup = [v["support"] for *_, v in assigned]
        npr = [len(v["product_ids"]) for *_, v in assigned]
        out.loc[i, FPG_COLUMNS] = [1, len(assigned), max(size), float(np.mean(size)), max(sup), float(np.mean(sup)),
                                   max(npr), float(np.mean(npr))]
        out.loc[i, GCS_COLUMNS] = [max(sims), float(np.mean(sims)), max_to, len(others)]
    return out
