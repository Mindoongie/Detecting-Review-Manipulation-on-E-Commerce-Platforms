# Pipeline một lệnh & kiểm tra rò rỉ tự động (TV1, Giai đoạn 2)

```powershell
python scripts/run_pipeline.py                                    # mock, cấu hình configs/pipeline.yaml
python scripts/run_pipeline.py --source interim --dataset yelpzip # dữ liệu thật (tự ingest từ data/raw/yelpzip nếu cần)
python scripts/run_pipeline.py --skip-invariance --model lightgbm # chạy nhanh khi đang phát triển
```

Kết quả nằm ở `outputs/pipeline/<dataset>/`:

| File | Nội dung |
|---|---|
| `comparison_val.csv` | B0, B1, B2, B3 × LogisticRegression / LightGBM trên **Validation** |
| `run_summary.json` | kích thước split, số phiên bản nhóm, độ phủ nhóm, thời gian từng bước, kết quả kiểm rò rỉ |
| `features/features_<stage>.parquet` | bảng đặc trưng từng stage (khóa `review_id`) |
| `features/groups*.parquet` | phiên bản nhóm theo schema dài của TV1 |
| `cache/<mã>/` | cache theo dấu vân tay dữ liệu + cấu hình (xóa hoặc `--no-cache` để tính lại) |

Tập **Test không bị chấm** trong pipeline này (chỉ mở ở GĐ4).

## Các bước và ai sở hữu

| Bước | Code | Chủ sở hữu |
|---|---|---|
| 1. Nạp + kiểm schema | `drm.pipeline.load_reviews` → `drm.raw_loaders`, `drm.schema` | TV1 |
| 2. Chia Train/Val/Test theo thời gian | `src/temporal_split.py` (`verify_no_leakage`) | TV5 |
| 3a. B2: đồng đánh giá theo cặp `pair_*` | `rmd/tv2/pairs.py` — **bản chính thức** | TV2 |
| 3b. B3: giao dịch → tập đóng LCM → phiên bản nhóm | `rmd/tv2/transactions.py` + `rmd/tv2/mining.py` (TV2), phiên bản nhóm ở `drm/stages/groups.py` (TV1) — **bản chính thức**, xem `docs/tv2_group_mining.md` | TV2 |
| 3c. B3: thành viên nhóm `fpg_*`, tương đồng nội dung `gcs_*` | `drm/stages/group_features.py`, làm sạch text bằng `text_pipeline.preprocess.clean_text` (TV3) — GCS **bản tham chiếu** | TV3 thay bằng MinHash/LSH + GCS |
| 3d. B3: burst, GTW, GD, GETF `tmp_*` | `src/group-temporal.mjs` gọi qua `drm/stages/temporal_bridge.py` (không sửa code TV4) | TV4 |
| 4. Kiểm rò rỉ tự động | `drm/leakcheck.py` | TV1 |
| 5. B0/B1 | `src/features/b0_features.py`, `b1_features.py` | TV5 |
| 6. Huấn luyện, metric | `src/models/baseline.py`, `src/metrics.py` | TV5 |

"Bản tham chiếu" nghĩa là TV1 viết bản tối thiểu để pipeline chạy được end-to-end và để có bộ kiểm thử
cho hợp đồng dữ liệu. Khi TV2/TV3 bàn giao module chính thức, chỉ cần giữ đúng hợp đồng dưới đây và trỏ
pipeline sang hàm mới; mọi kiểm tra rò rỉ vẫn tự chạy.

## Hợp đồng cho mỗi stage

* Nhận `reviews` **đã bỏ** `label`, `label_raw` (pipeline tự bỏ trước khi gọi).
* Trả về `DataFrame` có `review_id` (mỗi review đúng một dòng, đủ mọi review) + các cột số có tiền tố
  `pair_`, `fpg_`, `gcs_`, `tmp_`. Không có cột chữ, không có cột nhãn.
* Đặc trưng của review thuộc lô có mốc `T_k` chỉ dùng dữ liệu `timestamp <= T_k` (xem `docs/snapshot.md`).
* Nhóm: mỗi phiên bản là `{group_id, user_ids, product_ids, mined_through, support}`; mọi thành viên phải
  có review trên mọi sản phẩm hỗ trợ ở thời điểm `<= mined_through`. Phiên bản chỉ dùng cho lô có `T_k >= mined_through`.

## Kiểm tra rò rỉ tự động (`drm/leakcheck.py`)

1. **Cấu trúc** (`check_feature_table`): khóa hợp lệ, không trùng, không thiếu review, không có cột nhãn,
   cột đặc trưng đều là số, `decision_time` / `snapshot_cutoff` (nếu có) không sớm hơn review.
2. **Bằng chứng nhóm** (`check_group_versions`): nhóm không được "biết trước" review chưa xảy ra tại `mined_through`.
3. **Bất biến tương lai** (`check_future_invariance`): chạy lại stage trên dữ liệu bị **cắt cụt** tại cuối Train
   và cuối Validation. Đặc trưng của mọi review trước mốc cắt phải giống hệt bản chạy trên toàn bộ dữ liệu.
   Phép thử này bắt cả rò rỉ ngầm (ví dụ thống kê toàn cục tính trên cả tương lai) mà kiểm tra cấu trúc không thấy.
4. **Bất biến nhãn** (`check_label_invariance`): xáo nhãn rồi chạy lại, đặc trưng phải không đổi.
   Trong pipeline điều này được đảm bảo bằng cách bỏ cột nhãn trước khi gọi stage; hàm có sẵn để các TV tự kiểm module.

Có kiểm thử chứng minh bộ kiểm bắt được lỗi thật: một đặc trưng "tổng số review của user trên toàn dữ liệu"
bị `check_future_invariance` báo lỗi, còn bản tính lũy kế thì qua (`tests/test_pipeline_stage2.py`).

## Giao thức thời điểm chấm của TV4 — cập nhật 06/12/2026

TV4 đã bổ sung `--weekly`; cấu hình `stages.temporal.weekly: true` chuyển qua
bridge tới Node. Nhóm và review cùng tuần được chấm tại cuối Chủ nhật, sử dụng
bằng chứng đã có tới mốc đó. Burst giữ tín hiệu mạnh nhất trong bảy cửa sổ ngày
đã hoàn thành của tuần. Chỉ dùng với `snapshot_freq: W`. Kiểm thử bridge kiểm
tra nhóm cùng lô và bất biến khi thêm tuần tương lai. Báo cáo chạy thật:
[`reports/hien_yelpzip_real.md`](../reports/hien_yelpzip_real.md).

### Bối cảnh chế độ cũ (vẫn giữ khi không bật weekly)

TV1/TV5 chấm **theo lô** (quyết định tại cuối kỳ `T_k`, được dùng dữ liệu `<= T_k`). Module TV4 chấm **từng review**
tại đúng thời điểm `t` của nó, chỉ dùng lịch sử `< t` và nhóm có `mined_through < t`. Cả hai đều không rò rỉ, nhưng
với cách TV4, một nhóm chỉ có tác dụng với review **đăng sau** khi nhóm được khai phá. Trên mock, các nhóm cấu kết
đăng xong rồi mới bị phát hiện, nên `tmp_gtw/gd/getf` gần như luôn bằng 0 và chỉ phần burst có tín hiệu.
`fpg_*` và `gcs_*` dùng giao thức theo lô nên chấm được chính lô vừa khai phá.

Chế độ tuần mới khắc phục hạn chế trên; không so sánh hoặc ghép nhầm bảng xuất
của hai giao thức khi đánh giá B3.

## Hiệu năng (mock 19k review, máy cá nhân)

Lần chạy đầu: cặp 11s, khai phá nhóm hằng tuần 108s (315 phiên bản nhóm), TV4 17s, kiểm bất biến tương lai 153s,
tổng 338s. Lần sau dùng cache nên nhanh hơn nhiều; thêm `--skip-invariance` khi đang phát triển.

Khai phá nhóm hằng tuần là bước chậm nhất (FP-Max chạy lại ở mỗi mốc trên toàn bộ dữ liệu đã quan sát).
Module TV4 quét lịch sử gần bậc hai. Với YelpNYC nên khai phá tăng dần hoặc đặt `mining_freq: M`
(đánh đổi: nhóm chỉ chấm được lô sau mốc cuối tháng). Đo Runtime/Peak RAM chi tiết là việc của TV4 ở GĐ3.
