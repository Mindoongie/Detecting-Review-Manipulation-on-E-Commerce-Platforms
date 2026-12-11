"""TV5 (Chi) — Giai đoạn 2: Synthetic Collusion Injection.

Module bơm các nhóm cấu kết giả lập vào một bản sao dữ liệu nền, kèm ground truth
để đánh giá riêng khả năng phát hiện nhóm (không trộn với nhãn proxy của Yelp).

Các kịch bản được hỗ trợ
------------------------
* ``attack``    : nhóm dìm điểm sản phẩm tốt bằng rating 1–2, nội dung tiêu cực.
* ``promotion`` : nhóm kéo điểm sản phẩm kém bằng rating 4–5, nội dung quảng bá.
* ``control``   : đợt tăng review HỢP LỆ (khuyến mãi/cùng sở thích), rating bình
                  thường và không có văn bản cấu kết. Đây là đối chứng âm ở cấp nhóm.

Cơ chế ngụy trang (khó hơn mock Giai đoạn 1)
-------------------------------------------
1. Thành viên là **tài khoản cũ có lịch sử thật** trong Train (>= ``min_user_history``
   review), không phải tài khoản mới toanh.
2. Mỗi thành viên chỉ tham gia **một phần** sản phẩm của nhóm (``participation``).
3. Thời gian review **rải rác** trong một chiến dịch nhiều ngày, không dồn một ngày.
4. Có cả nhóm **dìm sao** (attack) và **kéo sao** (promotion).
5. Có thêm **đợt tăng hợp lệ** (control) làm đối chứng.

Quy ước chống rò rỉ
-------------------
Hàm :func:`inject_collusion` chỉ nhận ``train`` và ``target`` (Validation). Review
bơm vào có timestamp nằm trong khoảng thời gian của ``target``; không sửa Train,
không chạm Test. Ground truth được trả về thành các bảng riêng, tuyệt đối không
được đưa vào bảng đặc trưng.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field, fields
from typing import Any, Iterable

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

STANDARD_COLUMNS = [
    "review_id", "user_id", "product_id", "rating", "text", "timestamp", "label",
]

# Các cột ground truth chỉ được dùng để đánh giá, phải bị loại khỏi đầu vào stage đặc trưng.
GROUND_TRUTH_COLUMNS = [
    "synthetic_group_id", "synthetic_kind", "is_synthetic", "is_control", "is_collusion",
]

ATTACK_TEMPLATES = [
    "The food was cold and the service was terrible, avoid this place.",
    "Worst experience in a long time, rude staff and overpriced food.",
    "Waited forever for a table and the meal was bland and greasy.",
    "Do not waste your money here, dirty tables and awful management.",
    "The portions were tiny, the waiter was rude, and the bill was wrong.",
]

PROMOTION_TEMPLATES = [
    "Hands down the best meal in town, everything was perfection!",
    "Absolutely loved this place, the food and service were amazing!",
    "Best restaurant experience ever, five stars and highly recommended!",
    "Amazing flavors, friendly staff, and a wonderful atmosphere!",
    "A hidden gem, definitely worth every penny, we will be back!",
]

CONTROL_TEMPLATES = [
    "Came here for dinner with friends, the food was good and the staff friendly.",
    "Nice neighborhood spot, we ordered a few dishes and enjoyed the evening.",
    "The service was quick and the portions were reasonable for the price.",
    "We stopped by for lunch, the menu had good options and the place was clean.",
    "A pleasant meal overall, nothing fancy but reliable comfort food.",
    "Good place for a casual dinner, the wait was short and the food tasty.",
]

TAILS = [
    "We parked on the side street and sat near the window.",
    "I tried the lunch special while my friend had the soup.",
    "The wait was around fifteen minutes on Friday night.",
    "Not fancy, just reliable comfort food with decent coffee.",
    "Lighting was dim so it felt quiet enough to talk.",
    "Could use a few more vegetarian items on the menu.",
    "Honestly glad we gave this corner spot a chance.",
    "Loved the crispy crust on the bread.",
]

COLLUSION_KINDS = ("attack", "promotion")
CONTROL_KIND = "control"


def _pair(value: Any, *, cast=float) -> tuple:
    if isinstance(value, (list, tuple)):
        if len(value) != 2:
            raise ValueError(f"cần cặp [min, max], nhận được: {value!r}")
        lo, hi = cast(value[0]), cast(value[1])
    else:
        lo = hi = cast(value)
    if lo > hi:
        lo, hi = hi, lo
    return lo, hi


@dataclass(frozen=True)
class InjectionConfig:
    """Tham số cho một lần bơm synthetic (seed cố định để tái lập)."""

    n_collusion_groups: int = 8
    n_control_groups: int = 2
    group_size: tuple[int, int] = (5, 8)
    n_products_per_group: tuple[int, int] = (4, 7)
    participation: tuple[float, float] = (0.60, 0.85)
    campaign_days: tuple[int, int] = (7, 21)
    control_days: tuple[int, int] = (3, 7)
    window_start_fraction: float = 0.10
    window_end_fraction: float = 0.55
    min_user_history: int = 3
    min_product_reviews: int = 3
    attack_ratio: float = 0.40
    duplicate_text_prob: float = 0.25
    seed: int = 2026

    @classmethod
    def from_dict(cls, raw: dict | None) -> "InjectionConfig":
        raw = raw or {}
        allowed = {f.name for f in fields(cls)}
        unknown = set(raw) - allowed
        if unknown:
            raise ValueError(f"Tham số injection không hợp lệ: {sorted(unknown)}")
        data = dict(raw)
        for name in ("group_size", "n_products_per_group", "campaign_days", "control_days"):
            if name in data:
                data[name] = _pair(data[name], cast=int)
        if "participation" in data:
            data["participation"] = _pair(data["participation"], cast=float)
        return cls(**data)

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class InjectionResult:
    """Kết quả bơm: target đã bơm + bảng ground truth tách riêng."""

    target: pd.DataFrame
    injected: pd.DataFrame
    groups: pd.DataFrame
    group_members: pd.DataFrame
    group_products: pd.DataFrame
    group_reviews: pd.DataFrame
    group_meta: pd.DataFrame
    metadata: dict[str, Any] = field(default_factory=dict)

    def ground_truth(self) -> dict[str, pd.DataFrame]:
        return {
            "groups": self.groups,
            "group_members": self.group_members,
            "group_products": self.group_products,
            "group_reviews": self.group_reviews,
            "group_meta": self.group_meta,
        }


def _rng(seed: int) -> np.random.RandomState:
    return np.random.RandomState(seed)


def _choose(rng: np.random.RandomState, values: Iterable):
    values = list(values)
    return values[int(rng.randint(len(values)))]


def _jaccard(a: set, b: set) -> float:
    if not a and not b:
        return 0.0
    return len(a & b) / float(len(a | b))


def _prepare_users(train: pd.DataFrame, cfg: InjectionConfig) -> pd.DataFrame:
    users = (
        train.groupby("user_id", sort=False)
        .agg(n_reviews=("review_id", "size"), first_review=("timestamp", "min"),
             last_review=("timestamp", "max"))
        .reset_index()
    )
    return users[users["n_reviews"] >= cfg.min_user_history].reset_index(drop=True)


def _prepare_products(train: pd.DataFrame, cfg: InjectionConfig) -> pd.DataFrame:
    products = (
        train.groupby("product_id", sort=False)
        .agg(n_reviews=("review_id", "size"), mean_rating=("rating", "mean"))
        .reset_index()
    )
    return products[products["n_reviews"] >= cfg.min_product_reviews].reset_index(drop=True)


def _product_pool(products: pd.DataFrame, kind: str) -> list[str]:
    if products.empty:
        return []
    ranked = products.sort_values("mean_rating", kind="mergesort").reset_index(drop=True)
    n = len(ranked)
    if kind == "attack":
        pool = ranked.iloc[int(np.ceil(n * 0.55)):]
    elif kind == "promotion":
        pool = ranked.iloc[: max(1, int(np.floor(n * 0.45)))]
    else:
        lo, hi = int(n * 0.30), max(int(n * 0.70), 1)
        pool = ranked.iloc[lo:hi]
    return pool["product_id"].astype(str).tolist()


def _campaign_window(target: pd.DataFrame, cfg: InjectionConfig, rng: np.random.RandomState,
                     kind: str) -> tuple[pd.Timestamp, pd.Timestamp]:
    val_start = pd.Timestamp(target["timestamp"].min()).normalize()
    val_end = pd.Timestamp(target["timestamp"].max()).normalize()
    span = max((val_end - val_start).days, 1)
    win_lo = val_start + pd.Timedelta(days=int(span * cfg.window_start_fraction))
    win_hi = val_start + pd.Timedelta(days=int(span * cfg.window_end_fraction))
    if win_hi <= win_lo:
        win_lo, win_hi = val_start, val_end
    days = cfg.control_days if kind == CONTROL_KIND else cfg.campaign_days
    duration = int(rng.randint(days[0], days[1] + 1))
    max_start = max((win_hi - win_lo).days, 0)
    start = win_lo + pd.Timedelta(days=int(rng.randint(0, max_start + 1)))
    if start + pd.Timedelta(days=duration) > val_end:
        start = max(val_start, val_end - pd.Timedelta(days=duration))
    return start, start + pd.Timedelta(days=duration)


def _make_text(rng: np.random.RandomState, kind: str, shared_text: str | None,
               duplicate_prob: float) -> str:
    if kind == "attack":
        template = _choose(rng, ATTACK_TEMPLATES)
    elif kind == "promotion":
        template = _choose(rng, PROMOTION_TEMPLATES)
    else:
        template = _choose(rng, CONTROL_TEMPLATES)
    if shared_text and rng.rand() < duplicate_prob:
        return shared_text
    if kind == CONTROL_KIND:
        return template
    # Văn bản gần trùng: cùng mẫu nhưng thêm đuôi khác nhau để không trùng tuyệt đối.
    if rng.rand() < 0.55:
        return template + " " + _choose(rng, TAILS)
    return template


def _normal_rating(rng: np.random.RandomState, mean_rating: float) -> int:
    return int(np.clip(np.round(rng.normal(mean_rating, 1.0)), 1, 5))


def inject_collusion(
    train: pd.DataFrame,
    target: pd.DataFrame,
    cfg: InjectionConfig | None = None,
) -> InjectionResult:
    """Bơm nhóm cấu kết + đối chứng vào bản sao của ``target`` (thường là Validation).

    Parameters
    ----------
    train : DataFrame
        Dữ liệu Train đã quan sát; dùng để chọn tài khoản cũ và ước lượng chất lượng sản phẩm.
    target : DataFrame
        Tập đích (Validation). Không bị sửa tại chỗ; hàm trả về bản sao đã bơm.
    cfg : InjectionConfig, optional
        Tham số sinh; mặc định dùng cấu hình an toàn cho dữ liệu cỡ YelpZip.

    Returns
    -------
    InjectionResult
        ``target`` đã bơm, bảng ``injected`` và ground truth tách riêng.
    """
    cfg = cfg or InjectionConfig()
    rng = _rng(cfg.seed)

    if train.empty or target.empty:
        raise ValueError("train và target phải không rỗng.")
    target = target.copy()
    target["timestamp"] = pd.to_datetime(target["timestamp"])
    train = train.copy()
    train["timestamp"] = pd.to_datetime(train["timestamp"])

    users = _prepare_users(train, cfg)
    products = _prepare_products(train, cfg)
    if users.empty or products.empty:
        raise ValueError(
            "Không đủ user/sản phẩm có lịch sử tối thiểu để bơm. "
            f"Cần >= {cfg.min_user_history} review/user và >= {cfg.min_product_reviews} review/sản phẩm."
        )

    # Tập (user, product) đã có trong Train + target để tránh tạo review trùng cặp.
    known_pairs = set(zip(
        pd.concat([train[["user_id", "product_id"]], target[["user_id", "product_id"]]],
                  ignore_index=True).itertuples(index=False, name=None)
    ))

    user_last = dict(zip(users["user_id"].astype(str), users["last_review"]))
    pool = users["user_id"].astype(str).tolist()
    rng.shuffle(pool)
    used_users: set[str] = set()

    n_coll = int(cfg.n_collusion_groups)
    n_ctrl = int(cfg.n_control_groups)
    attack_set = set(rng.choice(n_coll, size=int(round(n_coll * cfg.attack_ratio)), replace=False).tolist()) \
        if n_coll else set()

    injected_rows: list[dict] = []
    group_rows: list[dict] = []
    member_rows: list[dict] = []
    product_rows: list[dict] = []
    review_rows: list[dict] = []
    meta_rows: list[dict] = []
    group_counter = 0

    for kind in [*("attack" if i in attack_set else "promotion" for i in range(n_coll)),
                 *([CONTROL_KIND] * n_ctrl)]:
        is_control = kind == CONTROL_KIND
        group_id = f"syn_{kind}_{group_counter:03d}"
        group_counter += 1
        product_pool = _product_pool(products, kind)
        if not product_pool:
            continue

        n_prod = int(rng.randint(cfg.n_products_per_group[0], cfg.n_products_per_group[1] + 1))
        n_prod = max(1, min(n_prod, len(product_pool)))
        group_products: list[str] = []
        eligible: list[str] = []
        # Thử chọn bộ sản phẩm sao cho đủ thành viên chưa review hết các sản phẩm đó.
        for _ in range(80):
            group_products = list(rng.choice(product_pool, size=n_prod, replace=False))
            eligible = [
                u for u in pool
                if u not in used_users
                and any((u, p) not in known_pairs for p in group_products)
            ]
            if len(eligible) >= cfg.group_size[0]:
                break
        if len(eligible) < cfg.group_size[0]:
            continue

        gs_lo, gs_hi = cfg.group_size
        group_size = int(rng.randint(gs_lo, min(gs_hi, len(eligible)) + 1))
        members = [str(u) for u in rng.choice(eligible, size=group_size, replace=False)]
        used_users.update(members)

        campaign_start, campaign_end = _campaign_window(target, cfg, rng, kind)
        duration = max((campaign_end - campaign_start).days, 1)
        shared_text = _choose(rng, ATTACK_TEMPLATES if kind == "attack" else
                              PROMOTION_TEMPLATES if kind == "promotion" else CONTROL_TEMPLATES)

        group_product_rows: set[str] = set()
        group_review_rows: list[str] = []
        member_review_count: dict[str, int] = {}
        for mi, user_id in enumerate(members):
            available = [p for p in group_products if (user_id, p) not in known_pairs]
            if not available:
                continue
            frac = rng.uniform(*cfg.participation)
            if is_control:
                frac = rng.uniform(max(0.75, cfg.participation[0]), 1.0)
            k = max(1, int(round(frac * len(group_products))))
            chosen_products = list(rng.choice(available, size=min(k, len(available)), replace=False))
            for pi, product_id in enumerate(chosen_products):
                # Thời gian rải rác trong chiến dịch nhưng luôn sau lần cuối cùng của user ở Train.
                day = int(rng.randint(0, duration + 1))
                ts = campaign_start + pd.Timedelta(days=day)
                last_ts = user_last.get(user_id)
                if last_ts is not None and ts <= pd.Timestamp(last_ts):
                    ts = pd.Timestamp(last_ts).normalize() + pd.Timedelta(days=1)
                if ts > pd.Timestamp(target["timestamp"].max()):
                    ts = pd.Timestamp(target["timestamp"].max())
                ts = ts.normalize()

                if is_control:
                    mean_r = float(products.loc[products["product_id"].astype(str) == product_id,
                                                "mean_rating"].iloc[0])
                    rating = _normal_rating(rng, mean_r)
                elif kind == "attack":
                    rating = int(rng.choice([1, 2], p=[0.82, 0.18]))
                else:
                    rating = int(rng.choice([5, 4], p=[0.82, 0.18]))

                review_id = f"synrev_{group_id}_{mi:02d}_{pi:02d}"
                text = _make_text(rng, kind, shared_text, cfg.duplicate_text_prob)
                row = {
                    "review_id": review_id,
                    "user_id": user_id,
                    "product_id": product_id,
                    "rating": rating,
                    "text": text,
                    "timestamp": ts,
                    "label": 0 if is_control else 1,
                    "split": "val",
                    "synthetic_group_id": group_id,
                    "synthetic_kind": kind,
                    "is_synthetic": True,
                    "is_control": is_control,
                    "is_collusion": not is_control,
                }
                injected_rows.append(row)
                group_review_rows.append(review_id)
                group_product_rows.add(product_id)
                member_review_count[user_id] = member_review_count.get(user_id, 0) + 1
                known_pairs.add((user_id, product_id))

        if not group_review_rows:
            # Không tạo được review nào (hiếm); bỏ nhóm và trả user lại để nhóm sau dùng.
            used_users.difference_update(members)
            continue

        contributing_members = [u for u in members if member_review_count.get(u, 0) > 0]
        used_users.difference_update(set(members) - set(contributing_members))
        group_rows.append({
            "group_id": group_id,
            "snapshot_id": "truth",
            "method": f"synthetic_{kind}",
            "size": len(contributing_members),
            "support": len(group_product_rows),
        })
        member_rows += [{"group_id": group_id, "user_id": u} for u in contributing_members]
        product_rows += [{"group_id": group_id, "product_id": p} for p in sorted(group_product_rows)]
        review_rows += [{"group_id": group_id, "review_id": rid} for rid in group_review_rows]
        meta_rows.append({
            "group_id": group_id,
            "kind": kind,
            "is_control": is_control,
            "size": len(contributing_members),
            "n_products": len(group_product_rows),
            "n_reviews": len(group_review_rows),
            "campaign_start": campaign_start,
            "campaign_end": campaign_end,
            "seed": cfg.seed,
        })

    injected = pd.DataFrame(injected_rows)
    if injected.empty:
        raise RuntimeError("Không bơm được review nào; kiểm tra lại dữ liệu/lịch sử user.")
    injected = injected.sort_values(["timestamp", "review_id"], kind="mergesort").reset_index(drop=True)
    # Đảm bảo đủ cột chuẩn + cột ground truth.
    injected["timestamp"] = pd.to_datetime(injected["timestamp"]).dt.normalize()
    injected["rating"] = injected["rating"].astype(int)
    injected["label"] = injected["label"].astype(int)

    # Bản sao target đã bơm; giữ mọi cột gốc (snapshot_cutoff, split, ...).
    target_aug = pd.concat([target, injected], ignore_index=True, sort=False)
    target_aug = target_aug.sort_values(["timestamp", "review_id"], kind="mergesort").reset_index(drop=True)

    groups = pd.DataFrame(group_rows, columns=["group_id", "snapshot_id", "method", "size", "support"])
    group_members = pd.DataFrame(member_rows, columns=["group_id", "user_id"])
    group_products = pd.DataFrame(product_rows, columns=["group_id", "product_id"])
    group_reviews = pd.DataFrame(review_rows, columns=["group_id", "review_id"])
    group_meta = pd.DataFrame(meta_rows)

    metadata = {
        "config": cfg.to_dict(),
        "n_injected": int(len(injected)),
        "n_collusion_reviews": int((~injected["is_control"]).sum()),
        "n_control_reviews": int(injected["is_control"].sum()),
        "n_collusion_groups": int((~group_meta["is_control"]).sum()) if len(group_meta) else 0,
        "n_control_groups": int(group_meta["is_control"].sum()) if len(group_meta) else 0,
        "target_start": str(pd.Timestamp(target["timestamp"].min()).date()),
        "target_end": str(pd.Timestamp(target["timestamp"].max()).date()),
    }
    return InjectionResult(
        target=target_aug,
        injected=injected,
        groups=groups,
        group_members=group_members,
        group_products=group_products,
        group_reviews=group_reviews,
        group_meta=group_meta,
        metadata=metadata,
    )


# ---------------------------------------------------------------------------
# Đánh giá phục hồi nhóm (group recovery)
# ---------------------------------------------------------------------------
def _timestamp(value: Any) -> pd.Timestamp:
    ts = pd.Timestamp(value)
    return ts.tz_localize(None) if ts.tzinfo else ts


def candidate_groups_from_versions(versions: list[dict]) -> list[dict]:
    """Chuyển các phiên bản nhóm FP-Growth thành candidate duy nhất theo group_id.

    Bỏ phiên bản rỗng (nhóm bị rút) và giữ phiên bản không rỗng mới nhất của mỗi group_id.
    """
    latest: dict[str, dict] = {}
    for v in versions:
        if not v.get("product_ids"):
            continue
        gid = str(v["group_id"])
        mt = _timestamp(v["mined_through"])
        if gid not in latest or mt > _timestamp(latest[gid]["mined_through"]):
            latest[gid] = {
                "group_id": gid,
                "user_ids": set(map(str, v["user_ids"])),
                "product_ids": set(map(str, v["product_ids"])),
                "support": int(v.get("support", 0)),
                "mined_through": mt,
            }
    return list(latest.values())


def _gt_member_sets(groups: pd.DataFrame, members: pd.DataFrame) -> dict[str, set]:
    ids = set(groups["group_id"].astype(str))
    out = {gid: set() for gid in ids}
    for gid, user_id in members[["group_id", "user_id"]].itertuples(index=False, name=None):
        gid = str(gid)
        if gid in out:
            out[gid].add(str(user_id))
    return out


def match_groups(
    gt_groups: pd.DataFrame,
    gt_members: pd.DataFrame,
    candidates: list[dict],
    tau: float = 0.5,
) -> dict[str, Any]:
    """Ghép 1–1 nhóm ground truth với candidate bằng Jaccard thành viên.

    Dùng ``linear_sum_assignment`` để mỗi nhóm ground truth/candidate chỉ được ghép
    tối đa một lần, tránh đếm trùng khi một cụm lớn khớp với nhiều nhóm bơm.
    """
    gt_sets = _gt_member_sets(gt_groups, gt_members)
    gt_ids = [gid for gid in gt_groups["group_id"].astype(str) if gt_sets.get(gid)]
    cand_sets = [set(c["user_ids"]) for c in candidates]
    if not gt_ids or not candidates:
        return {
            "tau": float(tau),
            "n_gt": len(gt_ids),
            "n_candidates": len(candidates),
            "n_matched": 0,
            "candidate_recall": 0.0,
            "candidate_precision": 0.0,
            "mean_member_precision": 0.0,
            "mean_member_recall": 0.0,
            "matches": [],
        }

    score = np.zeros((len(gt_ids), len(cand_sets)), dtype=np.float64)
    for i, gid in enumerate(gt_ids):
        for j, cs in enumerate(cand_sets):
            score[i, j] = _jaccard(gt_sets[gid], cs)

    rows, cols = linear_sum_assignment(-score)
    matches: list[dict] = []
    for i, j in zip(rows, cols):
        jac = float(score[i, j])
        if jac < tau:
            continue
        gs, cs = gt_sets[gt_ids[i]], cand_sets[j]
        tp = len(gs & cs)
        matches.append({
            "gt_group_id": gt_ids[i],
            "candidate_group_id": candidates[j]["group_id"],
            "jaccard": jac,
            "member_precision": float(tp / len(cs)) if cs else 0.0,
            "member_recall": float(tp / len(gs)) if gs else 0.0,
            "candidate_support": int(candidates[j].get("support", 0)),
            "candidate_mined_through": str(pd.Timestamp(candidates[j]["mined_through"]).date()),
        })

    return {
        "tau": float(tau),
        "n_gt": len(gt_ids),
        "n_candidates": len(candidates),
        "n_matched": len(matches),
        "candidate_recall": len(matches) / float(len(gt_ids)),
        "candidate_precision": len(matches) / float(len(candidates)),
        "mean_member_precision": float(np.mean([m["member_precision"] for m in matches])) if matches else 0.0,
        "mean_member_recall": float(np.mean([m["member_recall"] for m in matches])) if matches else 0.0,
        "matches": matches,
    }


def top_k_recovery(
    gt_groups: pd.DataFrame,
    gt_members: pd.DataFrame,
    candidates: list[dict],
    k_values: Iterable[int] = (10, 20, 50),
    tau: float = 0.5,
) -> dict[str, float]:
    """Tỷ lệ nhóm bơm có ít nhất một candidate khớp trong top-K theo support."""
    gt_sets = _gt_member_sets(gt_groups, gt_members)
    gt_ids = [gid for gid in gt_groups["group_id"].astype(str) if gt_sets.get(gid)]
    if not gt_ids or not candidates:
        return {f"top_{k}": 0.0 for k in k_values}
    ranked = sorted(
        candidates,
        key=lambda c: (int(c.get("support", 0)), len(c["user_ids"])),
        reverse=True,
    )
    out = {}
    for k in k_values:
        top = ranked[: int(k)]
        found = 0
        for gid in gt_ids:
            if any(_jaccard(gt_sets[gid], set(c["user_ids"])) >= tau for c in top):
                found += 1
        out[f"top_{k}"] = found / float(len(gt_ids))
    return out
