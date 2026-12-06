"""TV2 · GĐ2 — B2: đặc trưng đồng đánh giá theo cặp, tính trong snapshot (chỉ dùng review đã quan sát <= cutoff).

Hợp đồng (pipeline gọi trực tiếp, drm/pipeline.py):  pair_features(reviews, freq) -> DataFrame[review_id, pair_*]

Tại snapshot của review r = (u, p):
    co-reviewer v  : user khác u đã review p (đã quan sát)
    common(u, v)   : số sản phẩm cả u và v cùng review (gồm cả p)
    jaccard(u, v)  : common / |P(u) ∪ P(v)|, CHỈ tính khi common >= 2, ngược lại = 0

Vì sao Jaccard chỉ tính khi common >= 2: cặp chỉ chung đúng sản phẩm p không phải bằng chứng đồng đánh giá.
Nếu tính cả cặp này, hai user mới chỉ có 1 review trên cùng sản phẩm có Jaccard = 1/1 = 1. Trên YelpZip
67% user có bậc 1, nên bản tham chiếu cũ cho trung vị pair_max_jaccard = 0.67 và p75 = 1.0, tức là
đặc trưng đo "sản phẩm có user mới khác" chứ không đo đồng đánh giá (docs/tv2_group_mining.md).

Đặc trưng:
    pair_n_coreviewers      số co-reviewer
    pair_max_common_other   max số sản phẩm chung KHÁC p
    pair_max_jaccard        max Jaccard (common >= 2)
    pair_mean_top5_jaccard  trung bình 5 Jaccard lớn nhất (thiếu thì tính là 0)
    pair_n_common_ge2/ge3   số co-reviewer chung >= 2 / >= 3 sản phẩm
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import sparse

from drm.snapshot import build_snapshots

PAIR_COLUMNS = ["pair_n_coreviewers", "pair_max_common_other", "pair_max_jaccard",
                "pair_mean_top5_jaccard", "pair_n_common_ge2", "pair_n_common_ge3"]


def pair_features(reviews: pd.DataFrame, freq: str = "W") -> pd.DataFrame:
    r = reviews[["review_id", "user_id", "product_id", "timestamp"]].sort_values(
        ["timestamp", "review_id"], kind="mergesort").reset_index(drop=True)
    u_codes, u_index = pd.factorize(r["user_id"])
    p_codes, p_index = pd.factorize(r["product_id"])
    n_u, n_p = len(u_index), len(p_index)
    ts = r["timestamp"].values
    snaps = build_snapshots(r, freq)
    out = np.zeros((len(r), len(PAIR_COLUMNS)), dtype=np.float32)
    for row in snaps.itertuples(index=False):
        hi = np.searchsorted(ts, np.datetime64(row.cutoff), side="right")
        lo = 0 if pd.isna(row.prev_cutoff) else np.searchsorted(ts, np.datetime64(row.prev_cutoff), side="right")
        if hi == lo:
            continue
        # ma trận user × product đã quan sát tại cutoff (nhị phân)
        A = sparse.csr_matrix((np.ones(hi, dtype=np.float32), (u_codes[:hi], p_codes[:hi])), shape=(n_u, n_p))
        A.data[:] = 1.0
        deg = np.asarray(A.sum(axis=1)).ravel()
        Acsc = A.tocsc()
        batch_users = np.unique(u_codes[lo:hi])
        row_of = {u: i for i, u in enumerate(batch_users)}
        C = (A[batch_users] @ A.T).tocsr()   # số sản phẩm chung giữa user trong lô và mọi user
        for i in range(lo, hi):
            u, p = u_codes[i], p_codes[i]
            co = Acsc.indices[Acsc.indptr[p]:Acsc.indptr[p + 1]]
            co = co[co != u]
            if len(co) == 0:
                continue
            common = C[row_of[u], co].toarray().ravel()
            jac = np.where(common >= 2, common / np.maximum(deg[u] + deg[co] - common, 1.0), 0.0)
            top = np.sort(jac)[-5:]
            out[i] = (len(co), common.max() - 1, jac.max(), top.mean(),
                      (common >= 2).sum(), (common >= 3).sum())
    res = pd.DataFrame(out, columns=PAIR_COLUMNS)
    res.insert(0, "review_id", r["review_id"].values)
    return res
