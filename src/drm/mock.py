"""Sinh dữ liệu mẫu giả (mock) đúng schema để TV2–TV4 code song song khi chưa có raw data.

Dữ liệu mock mô phỏng các tính chất chính của YelpChi:
  * bậc user đuôi dài (đa số user < 3 review), sản phẩm có vài "điểm nóng";
  * tỷ lệ bị lọc ~13%, cao hơn ở user ít hoạt động (giống hành vi bộ lọc Yelp);
  * đợt tăng review HỢP LỆ (khuyến mãi) làm đối chứng cho phát hiện burst;
  * các NHÓM CẤU KẾT: cùng đánh giá một tập sản phẩm, trong cửa sổ thời gian ngắn,
    số sao cực đoan (nâng 5 sao hoặc dìm 1 sao), văn bản gần trùng theo mẫu của nhóm.
Nhóm thật được xuất kèm (method='synthetic', snapshot_id='truth') để tự kiểm module.
Đây KHÔNG phải bộ Synthetic Injection chính thức (của TV5, GĐ2) — chỉ dùng để phát triển.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .schema import GROUP_MEMBERS, GROUP_PRODUCTS, GROUP_REVIEWS, GROUPS, REVIEWS, coerce

POS = ["great", "amazing", "delicious", "friendly", "fresh", "cozy", "excellent", "perfect",
       "tasty", "clean", "attentive", "lovely", "authentic", "generous", "quick"]
NEG = ["bland", "rude", "slow", "dirty", "overpriced", "cold", "noisy", "greasy", "stale",
       "disappointing", "salty", "small", "messy", "awful", "soggy"]
NOUNS = ["food", "service", "staff", "pizza", "burger", "atmosphere", "waiter", "menu", "price",
         "portion", "dessert", "coffee", "room", "location", "bar", "patio", "brunch", "steak"]
FILLER = ["we came here on a friday night", "my friends recommended this place",
          "i have been here a few times", "stopped by for lunch", "came for a birthday dinner",
          "the place was packed", "parking was easy", "we waited about twenty minutes",
          "ordered the special", "came back again last week"]


def _sentence(rng, rating: int) -> str:
    good = rating >= 4 if rating != 3 else rng.random() < 0.5
    adj = POS if good else NEG
    noun = rng.choice(NOUNS)
    a = rng.choice(adj)
    if rng.random() < 0.15:  # câu phủ định — TV3 cần giữ dấu phủ định
        other = NEG if good else POS
        return f"the {noun} was not {rng.choice(other)} at all"
    return f"the {noun} was {a}" + (f" and {rng.choice(adj)}" if rng.random() < 0.4 else "")


def _genuine_text(rng, rating: int) -> str:
    n = int(rng.integers(2, 9))
    parts = [rng.choice(FILLER)] if rng.random() < 0.7 else []
    parts += [_sentence(rng, rating) for _ in range(n)]
    rng.shuffle(parts)
    return ". ".join(parts).capitalize() + "."


def _group_template(rng, promote: bool) -> list[str]:
    adj = POS if promote else NEG
    n = int(rng.integers(3, 6))
    return [f"the {rng.choice(NOUNS)} was {rng.choice(adj)}" for _ in range(n)] + \
           ([f"best place in town" if promote else "worst experience ever"])


def _from_template(rng, tmpl: list[str], promote: bool) -> str:
    parts = list(tmpl)
    # biến đổi nhẹ để thành "gần trùng" chứ không trùng tuyệt đối
    for _ in range(int(rng.integers(0, 3))):
        i = int(rng.integers(0, len(parts)))
        parts[i] = _sentence(rng, 5 if promote else 1)
    if rng.random() < 0.5:
        rng.shuffle(parts)
    return ". ".join(parts).capitalize() + ("!" if rng.random() < 0.5 else ".")


def make_mock(n_users=8000, n_products=150, n_reviews=20000, n_groups=12,
              start="2009-01-01", end="2012-12-31", filtered_rate=0.13, seed=42):
    """Trả về dict các bảng: reviews, groups, group_members, group_products, group_reviews."""
    rng = np.random.default_rng(seed)
    t0, t1 = pd.Timestamp(start), pd.Timestamp(end)
    n_days = (t1 - t0).days + 1
    users = np.array([f"u{i:05d}" for i in range(n_users)])
    prods = np.array([f"p{i:04d}" for i in range(n_products)])
    prod_q = rng.normal(3.8, 0.5, n_products).clip(2.0, 4.8)   # chất lượng sản phẩm

    # --- review thật: user theo phân phối đuôi dài, sản phẩm theo Zipf ---
    u_w = np.minimum(rng.pareto(1.3, n_users) + 0.3, 40.0)   # chặn trên để không có user review mọi sản phẩm
    u_w /= u_w.sum()
    p_w = 1.0 / np.arange(1, n_products + 1) ** 0.9
    p_w = rng.permutation(p_w)
    p_w /= p_w.sum()
    n_gen = int(n_reviews * 0.93)
    u_idx = rng.choice(n_users, size=int(n_gen * 1.6), p=u_w)
    p_idx = rng.choice(n_products, size=len(u_idx), p=p_w)
    pairs = pd.DataFrame({"u": u_idx, "p": p_idx}).drop_duplicates().head(n_gen)
    # thời gian: lượng review tăng dần theo năm (giống Yelp)
    day = (n_days * rng.beta(1.6, 1.0, len(pairs))).astype(int)
    pairs["day"] = day

    # đợt tăng review HỢP LỆ (khuyến mãi): một vài sản phẩm nhận nhiều review trong 1–2 tuần
    promo = []
    for _ in range(max(1, n_products // 30)):
        p = int(rng.integers(0, n_products))
        d0 = int(rng.integers(30, n_days - 30))
        k = int(rng.integers(25, 60))
        promo.append(pd.DataFrame({"u": rng.choice(n_users, k, p=u_w), "p": p,
                                   "day": d0 + rng.integers(0, 14, k)}))
    pairs = pd.concat([pairs] + promo, ignore_index=True).drop_duplicates(["u", "p"])

    rating = np.clip(np.round(rng.normal(prod_q[pairs["p"].values], 1.0)), 1, 5).astype(int)
    deg = pairs.groupby("u")["u"].transform("size").values
    # bộ lọc Yelp lọc mạnh user ít hoạt động; logit điều chỉnh để tỷ lệ tổng ~ filtered_rate
    base = np.where(deg < 3, 2.2, 0.6) * np.where((rating == 1) | (rating == 5), 1.3, 1.0)
    p_f = base / base.mean() * filtered_rate * 0.85
    label = (rng.random(len(pairs)) < np.clip(p_f, 0, 0.9)).astype(int)
    gen = pd.DataFrame({
        "user_id": users[pairs["u"].values],
        "product_id": prods[pairs["p"].values],
        "timestamp": t0 + pd.to_timedelta(np.clip(pairs["day"].values, 0, n_days - 1), unit="D"),
        "rating": rating,
        "text": [_genuine_text(rng, r) for r in rating],
        "label": label,
    })

    # --- nhóm cấu kết ---
    g_rows, gm_rows, gp_rows, gr_rows, grp_reviews = [], [], [], [], []
    next_user = n_users
    for g in range(n_groups):
        gid = f"truth_g{g:03d}"
        size = int(rng.integers(4, 12))
        # trộn tài khoản mới (chỉ dùng cho nhóm) và tài khoản cũ có lịch sử thật (ngụy trang)
        n_old = int(rng.integers(0, size // 2 + 1))
        old = list(rng.choice(users, n_old, replace=False))
        new = [f"u{next_user + i:05d}" for i in range(size - n_old)]
        next_user += size - n_old
        members = old + new
        targets = list(rng.choice(prods, int(rng.integers(3, 7)), replace=False))
        promote = rng.random() < 0.7
        tmpl = _group_template(rng, promote)
        d0 = int(rng.integers(60, n_days - 120))
        for j, p in enumerate(targets):
            dp = d0 + j * int(rng.integers(3, 20))
            # mỗi thành viên tham gia phần lớn (không nhất thiết toàn bộ) sản phẩm
            for u in members:
                if rng.random() < 0.85:
                    grp_reviews.append({
                        "user_id": u, "product_id": p,
                        "timestamp": t0 + pd.Timedelta(days=min(n_days - 1, dp + int(rng.integers(0, 4)))),
                        "rating": 5 if promote else 1,
                        "text": _from_template(rng, tmpl, promote),
                        "label": int(rng.random() < 0.8), "_gid": gid})
        g_rows.append({"group_id": gid, "snapshot_id": "truth", "method": "synthetic",
                       "size": len(members), "support": len(targets)})
        gm_rows += [{"group_id": gid, "user_id": u} for u in members]
        gp_rows += [{"group_id": gid, "product_id": p} for p in targets]

    grp = pd.DataFrame(grp_reviews)
    allr = pd.concat([gen, grp.drop(columns="_gid")], ignore_index=True)
    allr["_gid"] = [None] * len(gen) + list(grp["_gid"])
    allr = allr.drop_duplicates(["user_id", "product_id"], keep="last")
    allr = allr.sort_values(["timestamp", "user_id", "product_id"], kind="mergesort").reset_index(drop=True)
    allr["review_id"] = [f"mock_{i:07d}" for i in range(len(allr))]
    allr["label_raw"] = allr["label"].map({1: "Y", 0: "N"})
    allr["dataset"] = "mock"
    gr = allr.loc[allr["_gid"].notna(), ["_gid", "review_id"]].rename(columns={"_gid": "group_id"})
    reviews = coerce(allr.drop(columns="_gid"), REVIEWS)
    return {
        "reviews": reviews,
        "groups": coerce(pd.DataFrame(g_rows), GROUPS),
        "group_members": coerce(pd.DataFrame(gm_rows).drop_duplicates(), GROUP_MEMBERS),
        "group_products": coerce(pd.DataFrame(gp_rows), GROUP_PRODUCTS),
        "group_reviews": coerce(gr, GROUP_REVIEWS),
    }
