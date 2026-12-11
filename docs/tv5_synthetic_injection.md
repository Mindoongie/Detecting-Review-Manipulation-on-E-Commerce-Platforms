# TV5 (Chi) — Giai đoạn 2: Synthetic Collusion Injection & B2/B3 trên Validation

Tài liệu này mô tả phần việc **tuần 2 / Giai đoạn 2** của **TV5 (Chi)** theo
[`chốt.md`](../chốt.md): xây dựng bộ **Synthetic Collusion Injection** khó và đối chứng
hợp lệ, sau đó chạy thử **B2/B3** trên **Validation**. Test cuối vẫn giữ nguyên cho
Giai đoạn 4.

---

## 1. Phạm vi & nguyên tắc chống rò rỉ

| Thành phần | Quy ước |
|---|---|
| Dữ liệu nền | YelpZip subset (`data/interim/yelpzip/reviews.parquet`) hoặc mock |
| Nơi bơm | Chỉ **Validation**; không sửa Train, không chạm Test |
| Thời gian | Review bơm nằm trong khoảng `[val_start, val_end]` và sau `train_end` |
| Nhãn | Collusion `label=1`; control (hợp lệ) `label=0` |
| Ground truth | Bảng riêng `ground_truth/*.csv`; **không** đưa vào bảng đặc trưng |
| Tái lập | Seed cố định trong `configs/synthetic.yaml` |

Module bơm: [`src/synthetic_injection.py`](../src/synthetic_injection.py).  
Script chạy: [`scripts/run_synthetic_eval.py`](../scripts/run_synthetic_eval.py).

---

## 2. Các kịch bản bơm

### 2.1. `attack` — nhóm dìm điểm
- Chọn sản phẩm có **rating trung bình cao** ở Train (nhóm tốt bị dìm).
- Rating 1–2, nội dung tiêu cực.
- Thành viên là tài khoản cũ có lịch sử thật; chỉ tham gia một phần sản phẩm.

### 2.2. `promotion` — nhóm kéo điểm
- Chọn sản phẩm có **rating trung bình thấp** ở Train.
- Rating 4–5, nội dung quảng bá.
- Cùng cơ chế ngụy trang như `attack`.

### 2.3. `control` — đợt tăng hợp lệ (đối chứng âm)
- Mô phỏng khuyến mãi/cùng sở thích: nhiều user thật đánh giá cùng sản phẩm trong vài ngày.
- Rating lấy quanh chất lượng thật của sản phẩm; văn bản đa dạng, **không** dùng câu mẫu chung.
- `label=0`; được đánh giá riêng để đo việc bị gắn nhóm oan.

### 2.4. Cơ chế ngụy trang khó
1. **Tài khoản cũ có lịch sử thật**: chọn user có tối thiểu `min_user_history` review trong Train.
2. **Tham gia một phần**: mỗi thành viên chỉ review `participation` (60–85%) số sản phẩm của nhóm.
3. **Thời gian rải rác**: chiến dịch kéo dài 7–21 ngày, không dồn một ngày.
4. **Cả hai chiều**: có nhóm dìm sao (`attack`) và kéo sao (`promotion`).
5. **Văn bản gần trùng có kiểm soát**: một phần review dùng lại mẫu câu của nhóm để tạo tín hiệu GCS, phần còn lại thêm đuôi khác.

---

## 3. Ground truth & đánh giá phục hồi nhóm

Ground truth gồm:

| Bảng | Cột |
|---|---|
| `groups` | `group_id, snapshot_id='truth', method='synthetic_attack'/'synthetic_promotion'/'synthetic_control', size, support` |
| `group_members` | `group_id, user_id` |
| `group_products` | `group_id, product_id` |
| `group_reviews` | `group_id, review_id` |
| `group_meta` | loại nhóm, thời gian chiến dịch, số review, seed |

Đánh giá phục hồi nhóm dùng **Jaccard thành viên** và ghép **1–1** bằng
`scipy.optimize.linear_sum_assignment` để tránh một cụm lớn khớp với nhiều nhóm bơm:

- **Candidate Recall**: tỷ lệ nhóm bơm có ít nhất một candidate `J(G, Ĝ) ≥ τ`.
- **Member Precision / Recall**: trung bình trên các cặp đã ghép.
- **Top-K Recovery**: tỷ lệ nhóm bơm có candidate khớp trong top-K theo `support`.
- **Control matched**: số nhóm đối chứng bị gắn candidate (càng thấp càng tốt).

Ngưỡng mặc định `τ = 0.50`, Top-K = `10, 20, 50` trong `configs/synthetic.yaml`.

`Control matched` đo **false alarm ở tầng candidate**, không phải xác suất mô hình gắn cờ
review. Một đợt tăng review hợp lệ vẫn có thể bị FP-Growth gom thành nhóm; khi đó cần dùng
ngưỡng/kiểm chứng hành vi (B3) để tách khỏi nhóm cấu kết thật.

---

## 4. Đánh giá review-level

Script chạy B0/B1 (TV5) + B2/B3 (pipeline TV1–TV4) trên cùng mô hình bảng và báo cáo hai lớp:

1. **Mixed**: nhãn proxy Yelp + review synthetic (`label=1`).
2. **Synthetic-only**: review cấu kết bơm = positive; review nền **và** review control
   (đợt tăng hợp lệ) = negative. Đây là thước đo trực tiếp khả năng phát hiện review bơm,
   đồng thời phạt mô hình nếu gắn cờ oan đợt tăng hợp lệ.
3. **Recall@threshold-mixed**: dùng ngưỡng F1 tốt nhất trên Mixed, đo recall trên review bơm.

Lưu ý: B0 có thể đạt điểm cao ở Synthetic-only nếu kịch bản bơm chỉ khác biệt mạnh về
`rating`/độ dài văn bản; vì vậy cần đọc kèm kết quả phục hồi nhóm và kiểm tra control,
không chỉ nhìn AP review-level.

Kết quả lưu tại `outputs/synthetic/<dataset>/`:

| File | Nội dung |
|---|---|
| `synthetic_reviews.csv` | Review bơm kèm `synthetic_group_id`, `synthetic_kind`, `is_control` |
| `ground_truth/` | Bảng ground truth + `metadata.json` |
| `comparison_val.csv` | B0–B3 × mô hình trên Mixed |
| `synthetic_detection.csv` | B0–B3 × mô hình trên Synthetic-only |
| `scores_val.csv` | Điểm dự đoán từng review + cờ synthetic để error analysis |
| `group_recovery.json` | Jaccard 1–1, Candidate Recall, Top-K, P/R thành viên, control |
| `run_summary.json`, `report.md` | Tổng hợp và báo cáo đọc nhanh |
| `features/` | Đặc trưng B2/B3 và phiên bản nhóm do pipeline TV1–TV4 sinh ra |

---

## 5. Cách chạy

```bash
# Dữ liệu thật YelpZip (khuyến nghị)
python scripts/run_synthetic_eval.py --source interim --dataset yelpzip \
  --tv5-config config/config_yelpzip.yaml --model logistic_regression

# Chạy đủ 2 mô hình
python scripts/run_synthetic_eval.py --source interim --dataset yelpzip

# Mock nhanh để kiểm thử
python scripts/run_synthetic_eval.py --source mock --mock-reviews 10000 \
  --model logistic_regression

# Kiểm thử đơn vị
pytest tests/test_tv5_phase2.py -v
```

Tham số injection nằm trong [`configs/synthetic.yaml`](../configs/synthetic.yaml).

---

## 6. Kết quả chạy thử trên YelpZip (Validation, seed 2026)

Lệnh:

```bash
python scripts/run_synthetic_eval.py --source interim --dataset yelpzip \
  --tv5-config config/config_yelpzip.yaml --model logistic_regression
```

Thiết lập: Logistic Regression; Train 47.249 / Val 10.058 (chưa bơm) / Test 10.106
(không chạm); bơm **326** review (8 nhóm cấu kết + 2 nhóm control;
235 review cấu kết, 91 review control).

| Mức | Mixed AP | Synthetic-only AP | Recall@ngưỡng Mixed |
|---|---:|---:|---:|
| B0 | 0,2568 | 0,1333 | 0,996 |
| B1 | 0,2832 | 0,0129 | 0,009 |
| B2 | 0,2821 | 0,0130 | 0,004 |
| B3 | 0,2822 | 0,0130 | 0,013 |

Phục hồi nhóm: Candidate Recall **0,375**; Member Precision/Recall trung bình
**1,000 / 0,613**; Top-10/20/50 = **0,000 / 0,125 / 0,375**; control bị gắn candidate **2/2**.

Đọc kết quả:

- B0 bắt khá tốt nhóm `attack` nhờ rating 1–2, nhưng không có tín hiệu nhóm và bỏ sót
  `promotion`/control.
- B1–B3 huấn luyện trên nhãn proxy Yelp cho điểm rất thấp trên review bơm vào tài khoản cũ
  có lịch sử bình thường; các đặc trưng nhóm hiện chưa đủ để bù khoảng cách miền dữ liệu.
- FP-Growth chỉ phục hồi một phần nhóm (candidate là tập con thành viên), nên B3 chưa cải thiện
  rõ so với B1. Đây là việc cần xử lý ở Giai đoạn 3 (group-level scoring, hiệu chỉnh ngưỡng,
  có thể bổ sung synthetic vào Train với seed/kịch bản tách biệt).

Các con số trên là kết quả **chạy thử**, không phải kết quả Test cuối.

---

## 7. Giới hạn & việc tiếp theo

1. Đây là **chạy thử trên Validation**; chưa phải kết quả Test cuối.
2. Ground truth synthetic chỉ đo khả năng phát hiện **nhóm bơm**, không thay thế nhãn proxy Yelp.
3. Giai đoạn 3 sẽ dùng Validation để chốt `τ`, Top-K và ngưỡng mô hình; Giai đoạn 4 dùng
   **seed/kịch bản tách biệt** cho Synthetic Test cuối.
4. Khi TV2/TV3/TV4 bàn giao module chính thức, chỉ cần giữ nguyên hợp đồng stage của
   [`docs/pipeline.md`](pipeline.md); script này sẽ tự dùng module mới.
