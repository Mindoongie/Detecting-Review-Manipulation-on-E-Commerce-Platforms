# Detecting Review Manipulation on E-Commerce Platforms

BTL Khai phá dữ liệu: phát hiện review và nhóm cấu kết thao túng đánh giá trên nền tảng
thương mại điện tử (YelpChi → YelpNYC). Kế hoạch và phân công: [`chốt.md`](chốt.md).

## Cài đặt & kiểm thử

Yêu cầu Python >= 3.10 (các module chính) và Node.js >= 18 (module thời gian của TV4).

```bash
python -m venv .venv
.venv\Scripts\activate            # Linux/Mac: source .venv/bin/activate
pip install -r requirements.txt
python -m pytest -q               # toàn bộ test Python
npm test                          # test Node (node --test)
```

## Cấu trúc tổng hợp — Giai đoạn 1

### TV1 — Dữ liệu, schema & snapshot (nhánh `thaoanh`)

```
configs/default.yaml      cấu hình chung (seed, dataset, snapshot, mock, tham số TV2)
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
data/{raw,interim}/       KHÔNG commit (đã .gitignore); mock fixtures nhỏ được commit
```

Bắt đầu nhanh cho TV2–TV5 (chưa cần raw data):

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

### TV1 · GĐ2 — Pipeline một lệnh & kiểm rò rỉ tự động

```powershell
python scripts/run_pipeline.py                                    # mock -> B0, B1, B2, B3 trên Validation
python scripts/run_pipeline.py --source interim --dataset yelpzip # dữ liệu thật yelpzip
```

- `src/drm/pipeline.py`: nạp + kiểm schema → split TV5 → stage B2/B3 → kiểm rò rỉ → B0/B1 TV5 → huấn luyện.
- `src/drm/leakcheck.py`: kiểm cấu trúc, bằng chứng nhóm, bất biến tương lai (cắt cụt dữ liệu), bất biến nhãn.
- `src/drm/stages/`: bản tham chiếu B2 (`pairs.py`), FP-Max trên giao dịch TV2 (`groups.py`),
  `fpg_`/`gcs_` (`group_features.py`, dùng `clean_text` của TV3), cầu nối Node cho TV4 (`temporal_bridge.py`).
- Cấu hình `configs/pipeline.yaml`; chi tiết và hợp đồng stage: [`docs/pipeline.md`](docs/pipeline.md).

### TV2 — Định nghĩa giao dịch & khai phá tập phổ biến (nhánh `cuc`)

- `src/rmd/tv2/degree_eda.py`: thống kê phân phối bậc User–Product, user ít hoạt động, sản phẩm hot.
- `src/rmd/tv2/transactions.py`: dựng giao dịch `(product × cửa sổ 28 ngày)` cho FP-Growth.
- Tham số trong `configs/default.yaml` (mục `eda`, `mining`).
- Chi tiết: [`docs/tv2_transaction_definition.md`](docs/tv2_transaction_definition.md).

```python
import yaml
from rmd.tv2.degree_eda import run_degree_eda
from rmd.tv2.transactions import TxConfig, build_transactions

cfg = yaml.safe_load(open("configs/default.yaml", encoding="utf-8"))
eda = run_degree_eda(df, cfg["eda"]["low_activity_threshold"])
tx = build_transactions(df, TxConfig.from_dict(cfg["mining"]))
```

### TV3 — Tiền xử lý văn bản, EDA & TF-IDF cho B1 (nhánh `lanh`)

- `src/text_pipeline/preprocess.py`: chuẩn hóa timestamp UTC, giữ song song `text_raw`/`text_clean`,
  bảo toàn từ phủ định.
- `src/text_pipeline/eda.py`: EDA văn bản chỉ trên Train.
- `src/text_pipeline/tfidf_features.py`: TF-IDF/n-gram fit Train-only, chặn rò rỉ Val/Test.
- Cấu hình: `configs/text_stage1.json`; dữ liệu mẫu: `data/mock/reviews_text.jsonl`.
- Chi tiết: [`docs/lanh_giai_doan_1.md`](docs/lanh_giai_doan_1.md).

```bash
python -m src.text_pipeline.cli --input data/mock/reviews_text.jsonl \
  --config configs/text_stage1.json --train-cutoff 2024-01-10 \
  --val-cutoff 2024-01-20 --out outputs/demo_text_stage1
```

### TV4 — Thời gian, hành vi nhóm & GTW/GD/GETF (nhánh `hien`)

- `src/temporal.mjs`: chuẩn hóa thời gian, EDA ngày/tuần, đặc trưng hành vi cá nhân cho B1.
- `src/group-temporal.mjs`: burst cửa sổ quá khứ, GTW/GD/GETF, gộp nhóm về review, cờ thiếu bằng chứng nhóm.
- Cấu hình: `configs/temporal-stage2.json`; mock: `data/mock/*.jsonl`.
- Chi tiết: [`docs/hien_giai_doan_1.md`](docs/hien_giai_doan_1.md),
  [`docs/hien_giai_doan_2.md`](docs/hien_giai_doan_2.md).

```powershell
npm test
npm run demo
npm run demo:stage2
```

Lưu ý: mốc `--cutoff 2024-01-15` chỉ là ví dụ; mốc chia tập chính thức do TV5 chốt.
Module không huấn luyện B1; TV5 ghép bảng feature với nội dung của TV3 bằng `review_id`.

### TV5 — Chia tập, metric & baseline B0/B1 (nhánh `cheese`)

- `config/config.yaml`: cấu hình split theo thời gian, snapshot `W`, đặc trưng B0/B1,
  `LogisticRegression` & `LightGBM`, thước đo.
- `src/data_loader.py`: tải dữ liệu chuẩn hóa schema
  (`review_id, user_id, product_id, rating, text, timestamp, label`) hoặc sinh mock.
- `src/temporal_split.py`: chia Train/Val/Test 70/15/15 theo thời gian, căn ranh giới snapshot,
  `verify_no_leakage`, xuất `split_assignments.csv`.
- `src/metrics.py`: AUC-ROC, Average Precision, F1 (chốt ngưỡng trên Validation), Precision@K, Recall@K.
- `src/features/b0_features.py`, `src/features/b1_features.py`: đặc trưng B0 (8 đặc trưng review)
  và B1 (B0 + TF-IDF + hành vi cá nhân + thống kê sản phẩm + thời gian, nhân quả theo snapshot).
- `src/models/baseline.py`, `scripts/run_baselines.py`: huấn luyện và chạy end-to-end trên Validation,
  giữ nguyên Test cuối.
- Chi tiết: [`docs/tv5_benchmark_protocol.md`](docs/tv5_benchmark_protocol.md).

```bash
pytest tests/test_tv5_phase1.py -v
python scripts/run_baselines.py
python scripts/run_baselines.py --config config/config_yelpzip.yaml  # dữ liệu thật yelpzip
```

## Tài liệu

- Dữ liệu & schema: [`docs/data.md`](docs/data.md), [`docs/schema.md`](docs/schema.md)
- Snapshot chống rò rỉ: [`docs/snapshot.md`](docs/snapshot.md)
- Pipeline một lệnh & kiểm rò rỉ tự động (TV1 GĐ2): [`docs/pipeline.md`](docs/pipeline.md)
- TV2: [`docs/tv2_transaction_definition.md`](docs/tv2_transaction_definition.md)
- TV3: [`docs/lanh_giai_doan_1.md`](docs/lanh_giai_doan_1.md)
- TV4: [`docs/hien_giai_doan_1.md`](docs/hien_giai_doan_1.md),
  [`docs/hien_giai_doan_2.md`](docs/hien_giai_doan_2.md)
- TV5: [`docs/tv5_benchmark_protocol.md`](docs/tv5_benchmark_protocol.md)

## Raw data

### Chạy phần Hiền trên YelpZip thật

Đặt CSV tại `data/raw/yelpzip/yelpzip_sub.csv`. Trên Windows, môi trường riêng
của dự án là `.venv`:

Phiên bản thư viện đã dùng được lưu ở `requirements-hien-lock.txt`. Khi tạo
lại môi trường: `python -m venv .venv`, rồi
`.venv/Scripts/python.exe -m pip install -r requirements-hien-lock.txt`.

```powershell
.venv/Scripts/python.exe scripts/ingest_raw.py
.venv/Scripts/python.exe scripts/run_hien_real.py
```

Đầu ra ở `outputs/hien_real/`: EDA Train, đặc trưng thời gian cá nhân và nhóm
cho Train/Validation, phiên bản nhóm, kiểm tra bất biến tương lai và biểu đồ.
Script không trích feature hay chấm Test. Nhóm dùng bản tham chiếu FP-Max
của TV1 theo cấu hình TV2; các ngưỡng thời gian chưa được tinh chỉnh.
Lệnh chạy thật dùng `--weekly` cho chỉ số nhóm và burst: chấm ở cuối tuần,
khớp giao thức snapshot của nhóm. Bảng B1 cá nhân giữ lịch sử trước ngày
review (đặc trưng bảo thủ, vẫn hợp lệ tại cuối tuần). CLI mặc định giữ chế độ
trước ngày review để tương thích; pipeline chung đã bật `stages.temporal.weekly: true`.

Xem [`docs/data.md`](docs/data.md). Đặt file vào `data/raw/yelpzip/` (hoặc chạy `python scripts/make_sub_from_zip.py`) rồi chạy `python scripts/ingest_raw.py`.
