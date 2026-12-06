# Lanh / TV3 — Báo cáo & Bàn giao Giai đoạn 1

**Trạng thái:** Đã hoàn thành toàn bộ phần việc của **TV3 — Giai đoạn 1** cả trên mã nguồn/kiểm thử lẫn **dữ liệu thật `yelpzip` (67,413 review)** theo đúng mốc chia Train/Val/Test của TV5 (`temporal_split.py`, `config/config_yelpzip.yaml`).

---

## 1. Phạm vi, đối chiếu công việc và tình trạng dữ liệu

| Yêu cầu của TV3 (GĐ 1) | Tình trạng | Chi tiết đã triển khai |
| :--- | :--- | :--- |
| EDA văn bản (độ dài, tần suất từ, tỷ lệ trùng thô) | **Đã hoàn thành trên `yelpzip`** | Xuất `eda_summary.json`, top unigram/bigram, thống kê trùng lặp chính xác trên cả bản gốc và bản sạch; **chỉ chạy trên tập Train (`47,249` review)**. |
| Lưu song song 2 bản (`text_raw` & `text_clean`), giữ dấu phủ định | **Đã hoàn thành trên `yelpzip`** | Lưu song song `text_raw` (nguyên gốc) và `text_clean` (bỏ HTML/URL, mở rộng viết tắt phủ định, giữ nguyên nhóm từ phủ định) vào `dual_text_corpus.parquet` (`67,413` dòng). |
| Bộ trích xuất TF-IDF / n-gram (chỉ fit trên Train) cấp cho B1 | **Đã hoàn thành trên `yelpzip`** | `TfidfB1Extractor` (`ngram_range=(1, 2)`, `max_features=20,000`), chặn lỗi nếu fit trên `val`/`test`; xuất ma trận thưa `.npz` và bảng `b1_text_features.parquet` (`(67413, 26)`, 0 null). |
| Kiểm thử chống rò rỉ & tài liệu bàn giao | **Đã hoàn thành** | Bộ unit test `pytest` đạt **7/7**; tài liệu cập nhật tại `docs/lanh_giai_doan_1.md`. |

**Nguồn dữ liệu thật đã chạy:** `data/raw/yelpzip/yelpzip_sub.csv` -> chuẩn hóa qua `scripts/ingest_raw.py` thành `data/interim/yelpzip/reviews.parquet` (`67,413` review, `32,845` user, `200` nhà hàng, `2005-02-15` -> `2015-01-10`). Các bản nhẹ (bảng EDA, từ điển/extractor TF-IDF và `b1_text_features.parquet`) được lưu để nhóm dùng trực tiếp tại `reports/yelpzip_text_stage1/`; các file nặng (`dual_text_corpus.parquet` và `tfidf_*.npz`) giữ cục bộ trong `outputs/yelpzip_text_stage1/` (gitignored). Bộ mock `data/mock/reviews_text.jsonl` tiếp tục giữ làm fixture kiểm thử tự động.

---

## 2. Hợp đồng dữ liệu và quy ước chống rò rỉ

Module đọc được các định dạng `.jsonl`, `.csv`, `.parquet` với các cột bắt buộc:

| Cột đầu vào | Quy tắc kiểm tra |
| :--- | :--- |
| `review_id` | Chuỗi khác rỗng, duy nhất toàn bộ file |
| `user_id`, `product_id` | Chuỗi khác rỗng; giữ nguyên ID nguồn |
| `timestamp` | `YYYY-MM-DD` (quy ước `00:00:00Z` UTC) hoặc ISO datetime có `Z`/offset; từ chối chuỗi mơ hồ múi giờ |
| `text` | Cột văn bản bắt buộc tồn tại; giá trị null/rỗng được chuyển thành `""` và gắn cờ `text_is_empty=1` (không âm thầm xóa dòng) |

**Nguyên tắc chống rò rỉ:**
- **Whitelist cột đầu vào:** Cột `label` / `filtered` bị loại ngay khi load, tuyệt đối không tham gia tiền xử lý, EDA hay trích xuất đặc trưng.
- **Snapshot cutoff:** Loại bỏ toàn bộ review có `timestamp_utc > snapshot_cutoff`.
- **Phân chia Train / Val / Test:** Hỗ trợ phân tách theo `--train-cutoff` và `--val-cutoff` (hoặc nhận cột `split` đã chốt từ TV5).
- **Fit-on-Train-only:** Cả EDA văn bản lẫn `TfidfVectorizer` (và `TruncatedSVD` nếu bật `svd_components > 0`) chỉ chạy/fit trên `split == "train"`. Truyền dữ liệu có lẫn `val`/`test` vào `TfidfB1Extractor.fit()` sẽ báo lỗi `Anti-leakage violation`.

---

## 3. Lưu song song 2 bản văn bản & xử lý dấu phủ định

Bảng `dual_text_corpus.csv` (hoặc `.parquet`) lưu song song `text_raw` và `text_clean` theo khóa `review_id`:

- **`text_raw`**: giữ nguyên chữ hoa/thường, dấu câu, URL, HTML gốc để tính đặc trưng bề mặt và đối chiếu Error Analysis ở Giai đoạn 4.
- **`text_clean`**:
  1. Giải mã HTML entity và loại thẻ HTML (`remove_html=true`), loại URL (`remove_urls=true`).
  2. Chuẩn hóa dấu nháy và **mở rộng viết tắt trước khi bỏ dấu câu** (`won't -> will not`, `can't -> cannot`, `shan't -> shall not`, `ain't -> is not`, `*n't -> * not` như `didn't -> did not`, `isn't -> is not`).
  3. Chuyển chữ thường (`lowercase=true`), bỏ dấu câu nhưng giữ chữ cái, chữ số (`keep_digits=true`) và khoảng trắng chuẩn hóa.
  4. **Giữ nguyên từ phủ định** (`no`, `not`, `never`, `neither`, `nor`, `none`, `nothing`, `nowhere`, `cannot`, `hardly`, `barely`, `scarcely`, `without`). Khi bật `use_stopwords=true`, `strip_negation_from_stopwords()` tự động loại nhóm từ này khỏi danh sách stopword.

---

## 4. Đầu ra EDA văn bản (chỉ trên Train) & Đặc trưng B1 cho TV5

### A. EDA văn bản (`<out>/eda/`)
- `eda_summary.json`: số lượng review/user/product trên Train, tỷ lệ rỗng sau làm sạch, tỷ lệ chứa từ phủ định, phân phối độ dài (`min`, `p25`, `median`, `mean`, `p75`, `p95`, `max`) theo ký tự gốc / từ sạch / số câu, thống kê từ vựng (`vocab_size`, `type_token_ratio`, `hapax_rate`, `negation_token_rate`), và thống kê trùng lặp chính xác trên `text_raw` vs `text_clean` (`excess_duplicate_rate`, `in_duplicate_cluster_rate`, số cụm trùng khác user, số cụm lặp trên cùng sản phẩm).
- `eda_word_freq.csv`, `eda_bigram_freq.csv`, `eda_raw_duplicates.csv`, `eda_clean_duplicates.csv`.

### B. Đầu ra TF-IDF / n-gram cho B1 (`<out>/tfidf/`)
Khóa ghép với đặc trưng hành vi/thời gian của TV4 là **`review_id`** (giữ `user_id`, `product_id`, `decision_time`, `snapshot_cutoff`, `split` để truy vết — **không đưa các cột khóa/mốc vào mô hình**):
- **Cho Logistic Regression B1:** `tfidf_train.npz`, `tfidf_val.npz`, `tfidf_test.npz` (khớp thứ tự `tfidf_<split>_review_ids.json`), `tfidf_feature_names.json`, `tfidf_vocab_summary.json`, `tfidf_extractor.joblib`.
- **Cho LightGBM / bảng tổng hợp B1 (`b1_text_features.csv` / `.parquet`):**

| Nhóm | Cột feature | Định nghĩa |
| :--- | :--- | :--- |
| Bề mặt (`text_raw`) | `text_char_len`, `text_raw_word_count`, `text_sentence_count`, `text_uppercase_ratio`, `text_digit_ratio`, `text_exclamation_count`, `text_question_count` | Độ dài, câu, tỷ lệ chữ hoa/số, số dấu `!`, `?` của từng review |
| Sạch & Phủ định (`text_clean`) | `text_clean_char_len`, `text_word_count`, `text_avg_word_len`, `text_unique_word_ratio`, `text_negation_count`, `text_has_negation`, `text_is_empty` | Độ dài từ sạch, đa dạng từ vựng (TTR), số lượng & cờ phủ định, cờ rỗng |
| Tóm tắt TF-IDF (fit trên Train) | `tfidf_oov_token_ratio`, `tfidf_nnz`, `tfidf_max`, `tfidf_sum`, `tfidf_mean_nonzero`, `tfidf_entropy` | Tỷ lệ từ ngoài từ điển Train, số n-gram khác 0, trọng số max/sum/mean và entropy phân bố trọng số TF-IDF |
| SVD (tùy chọn) | `tfidf_svd_00..` | Chỉ sinh khi `svd_components > 0` (fit trên Train) |

---

## 5. Kết quả thực nghiệm Giai đoạn 1 trên `yelpzip` & kiểm chứng

### A. Kết quả chạy trên dữ liệu thật `yelpzip` (`outputs/yelpzip_text_stage1`)

Phân chia theo đúng ranh giới tuần của TV5 (`temporal_train_val_test_split`, `70/15/15`):
- **Train:** `47,249` review (`2005-02-15` $\rightarrow$ `2013-10-06`; `22,284` user; `199` nhà hàng)
- **Validation:** `10,058` review (`2013-10-07` $\rightarrow$ `2014-06-01`)
- **Test:** `10,106` review (`2014-06-02` $\rightarrow$ `2015-01-10`, hoàn toàn không dùng khi EDA/fit TF-IDF)

**Kết quả EDA văn bản (chỉ trên tập Train `47,249` review):**
- **Độ dài văn bản gốc (`text_raw`, ký tự):** min `1`, p25 `266`, trung vị `507`, trung bình `672.06`, p75 `894`, p95 `1,811`, max `8,346`.
- **Độ dài văn bản sạch (`text_clean`, số từ):** min `0`, p25 `49`, trung vị `95`, trung bình `126.04`, p75 `168`, p95 `339`, max `1,544`; số câu trung vị `7` (trung bình `9.21`).
- **Tỷ lệ rỗng sau làm sạch:** `2 / 47,249` (`0.0042%`).
- **Tần suất từ & phủ định:** `5,955,470` tổng token, `49,056` từ duy nhất (`type-token ratio = 0.00824`), `20,538` hapax (`41.87%` vocab). Có **33,167 / 47,249 review (70.20%)** chứa từ phủ định (`97,709` lượt, `1.64%` tổng token). Từ `not` đứng thứ **11** toàn corpus Train (`67,724` lần), bigram `do not` đứng thứ **13** (`11,119` lần) — khẳng định việc mở rộng viết tắt và giữ dấu phủ định là rất cần thiết.
- **Tỷ lệ trùng thô / trùng sạch:**
  - Trên `text_raw`: **40 cụm trùng** (`82` dòng trong cụm, `0.174%`; `42` dòng dư, `0.089%`; `13` cụm khác user; `5` cụm cùng sản phẩm).
  - Trên `text_clean`: **61 cụm trùng** (`151` dòng trong cụm, `0.320%`; `90` dòng dư, `0.190%`; `35` cụm khác user; `9` cụm cùng sản phẩm). Các cụm trùng chính xác đa phần là câu ngắn quen thuộc (`love it` 7 lần, `love this place` 5 lần, `the best` 5 lần, `yum` 5 lần), cho thấy Giai đoạn 2 cần **MinHash/LSH** để bắt các cặp *gần trùng* dài hơn chứ không thể chỉ dựa vào trùng chính xác.

**Đặc trưng TF-IDF / n-gram cho B1 (fit chỉ trên Train):**
- Từ điển đóng băng trên Train: **20,000 n-gram** (`ngram_range=(1, 2)`, `sublinear_tf=True`), trong đó giữ lại **433 n-gram có dấu phủ định**.
- Bảng `b1_text_features.parquet`: kích thước **`(67413, 26)`**, **0 giá trị null**, sẵn sàng ghép theo `review_id`.

### B. Kiểm thử tự động (`pytest`) & lệnh tái lập

Kiểm thử bằng `pytest tests/test_text_stage1.py -v` (Python 3.14.4) đạt **7/7 test cases**:
- Chuẩn hóa UTC timestamp (hỗ trợ cả chuỗi ISO và `datetime64` từ Parquet) và từ chối định dạng thiếu múi giờ / sai lịch.
- Kiểm tra schema, từ chối `review_id` trùng hoặc thiếu cột bắt buộc.
- Bảo toàn `text_raw` và giữ dấu phủ định (`not`, `never`, `no`, mở rộng `didn't`, `isn't`, `won't`) kể cả khi bật lọc stopword.
- Kiểm thử chống rò rỉ: đảo toàn bộ `label`, sửa văn bản `val`/`test` và thêm dòng sau `snapshot_cutoff` không làm thay đổi EDA Train, từ điển TF-IDF, `tfidf_train.npz` hay các dòng Train trong `b1_text_features.csv`.
- Chặn lỗi khi gọi `TfidfB1Extractor.fit()` trên dữ liệu có lẫn `val`/`test`.
- Đối chiếu EDA trùng thô/sạch tính tay trên `data/mock/reviews_text.jsonl`.
- Chạy end-to-end định dạng `.parquet` có bật `svd_components=4`, không có NaN.

```bash
python -m pytest tests/test_text_stage1.py -v
python scripts/ingest_raw.py
python -m src.text_pipeline.cli \
  --input data/interim/yelpzip/reviews.parquet \
  --config configs/text_stage1.json \
  --train-cutoff 2013-10-06 \
  --val-cutoff 2014-06-01 \
  --format parquet \
  --out outputs/yelpzip_text_stage1
```

---

## 6. Việc cần phối hợp tiếp sang Giai đoạn 2

1. **Chi / TV5 & Thanh / TV1:** Ghép `reports/yelpzip_text_stage1/tfidf/b1_text_features.parquet` (đã push sẵn, hoặc `tfidf_<split>.npz` nếu chạy full sparse) theo khóa `review_id` để đối chiếu/bổ sung cho B1 hiện có trong `src/features/b1_features.py`.
2. **Lanh / TV3 (GĐ2):** Triển khai **MinHash + LSH** và **rescore chính xác** (Jaccard / TF-IDF Cosine) để tìm cặp/nhóm review gần trùng trên `text_clean` của `yelpzip`, cùng chỉ số **Group Content Similarity (GCS)** gắn vào nhóm ứng viên của TV2 (Cúc).
