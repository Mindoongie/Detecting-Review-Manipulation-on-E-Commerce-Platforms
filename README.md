# Detecting Review Manipulation on E-Commerce Platforms

BTL Khai phá dữ liệu: phát hiện review và nhóm cấu kết thao túng đánh giá (YelpChi → YelpNYC).
Kế hoạch và phân công: [`chốt.md`](chốt.md).

## Cài đặt

```bash
python -m venv .venv
.venv\Scripts\activate            # Linux/Mac: source .venv/bin/activate
pip install -r requirements.txt
python -m pytest -q               # kiểm thử nền
```

## Cấu trúc

```
configs/default.yaml      cấu hình chung (seed, dataset, tần suất snapshot, mock)
src/drm/
  schema.py               hợp đồng dữ liệu: reviews, snapshots, groups*, features
  io.py                   read_table / write_table (Parquet mặc định, CSV dự phòng) + kiểm schema
  snapshot.py             cắt snapshot theo mốc thời gian + kiểm tra rò rỉ (compute_by_snapshot)
  raw_loaders.py          đọc raw Yelp (SQLite YelpChi / metadata+reviewContent / CSV)
  quality.py              báo cáo chất lượng dữ liệu
  mock.py                 sinh dữ liệu mock đúng schema
scripts/
  make_mock.py            -> data/mock/
  ingest_raw.py           raw -> data/interim/<dataset>/ + reports/data_quality_<dataset>.md
docs/                     tài liệu schema, snapshot, nguồn dữ liệu
tests/                    pytest
data/{raw,interim,mock}/  KHÔNG commit (đã .gitignore)
```

## Bắt đầu nhanh cho TV2–TV5 (chưa cần raw data)

```bash
python scripts/make_mock.py
```

```python
import sys; sys.path.insert(0, "src")
import pandas as pd
from drm.io import read_table
from drm.snapshot import compute_by_snapshot

reviews = read_table("data/mock", "reviews")

def my_features(snap):            # snap.observed: mọi review <= cutoff, KHÔNG có nhãn
    cnt = snap.observed.groupby("user_id").size()
    return pd.DataFrame({"review_id": snap.batch["review_id"].values,
                         "beh_user_n_reviews": snap.batch["user_id"].map(cnt).values})

feats = compute_by_snapshot(reviews, my_features, freq="W")   # tự kiểm tra rò rỉ
```

`data/mock/` còn có `groups`, `group_members`, `group_products`, `group_reviews` chứa các nhóm cấu kết
"thật" đã cài sẵn (`method='synthetic'`) để TV2–TV4 tự kiểm module của mình.

Chi tiết: [`docs/schema.md`](docs/schema.md), [`docs/snapshot.md`](docs/snapshot.md), [`docs/data.md`](docs/data.md).

## Raw data

Xem [`docs/data.md`](docs/data.md). Đặt file vào `data/raw/yelpchi/` rồi chạy `python scripts/ingest_raw.py`.
