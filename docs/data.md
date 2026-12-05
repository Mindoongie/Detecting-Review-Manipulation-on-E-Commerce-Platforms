# Nguồn dữ liệu thô

## Dataset đang dùng: YelpZip (chốt 2026-12-05)

Chưa xin được YelpChi gốc có text, nên nhóm dùng **YelpZip** (Rayana & Akoglu 2015): 608,458 review,
260,239 user, 5,044 nhà hàng (NY, NJ, VT, CT, PA), 2004-10-20 → 2015-01-10, 13.22% bị lọc.
Bản nhận được là một file `yelpzip.csv` (nằm trong `Yelp-Dataset.zip`), cột:

```
,user_id,prod_id,rating,label,date,text,tag
```

- `text` là văn bản **gốc** (còn dấu câu, chữ hoa, từ phủ định).
- `label` -1 = bị lọc (fake), 1 = recommended; `tag` (fake/real) trùng với `label` — loader kiểm tra hai cột khớp nhau.
- Không có `review_id` gốc: dùng `yelpzip_<số thứ tự dòng>` (cột đầu tiên của file).
- Không chia sẵn train/test, không cân bằng nhãn, không có cột đặc trưng tính sẵn.
- YelpNYC (359k review) nằm trọn trong YelpZip, nên lát cắt tăng quy mô ở GĐ3 có thể cắt từ chính YelpZip.

Đặt file vào `data/raw/yelpzip/yelpzip.csv` (thư mục `data/raw/` không commit — mỗi người tự đặt file), rồi:

```bash
python scripts/ingest_raw.py                                         # configs/default.yaml trỏ sẵn vào yelpzip
python scripts/run_baselines.py --config config/config_yelpzip.yaml  # B0/B1 của TV5 trên YelpZip
```

Kết quả: `data/interim/yelpzip/reviews.parquet` (608,458 dòng), `snapshots.parquet` (516 mốc tuần),
báo cáo `reports/data_quality_yelpzip.md`.

> Bộ Kaggle `virenraina/yelp-fake-review-dataset` (`new_data_train.csv`/`new_data_test.csv`) **không dùng**:
> text đã làm sạch (mất dấu câu, stopword), cân bằng 50/50, chia sẵn train/test, có cột hồ sơ user
> tại thời điểm crawl (`reviewCount`, `friendCount`, `fanCount`...) gây rò rỉ thông tin tương lai.

## YelpChi (dự kiến ban đầu, chưa có)

Bản có đủ **văn bản, user_id, product_id, review_id, ngày, nhãn filtered/recommended** là bản gốc của
Mukherjee et al. (2013), được Rayana & Akoglu (2015) phát hành lại. Trang ODDS (Stony Brook) mô tả dữ liệu
nhưng **không có link tải công khai**: phải gửi email xin tác giả (Shebuti Rayana, địa chỉ ghi trên trang).

- YelpChi: https://odds.cs.stonybrook.edu/?p=565 (201 khách sạn và nhà hàng ở Chicago, 38,063 reviewer)
- YelpNYC: https://odds.cs.stonybrook.edu/?p=552 (923 nhà hàng, 160,225 reviewer)
- YelpZip: https://odds.cs.stonybrook.edu/?p=562

> Lưu ý: bản YelpChi trong DGL / PyG / CARE-GNN (`YelpChi.mat`) chỉ có ma trận đặc trưng 32 chiều đã tính sẵn,
> **không có text, user_id, timestamp** nên không dùng được cho dự án này.

## Đặt file

| Định dạng nhận được | Đặt vào | Quy đổi nhãn |
|---|---|---|
| `yelpResData.db`, `yelpHotelData.db` (SQLite, bảng `review`) | `data/raw/yelpchi/` | `flagged`: Y/YR thành 1, N/NR thành 0 |
| `yelpzip.csv` (header `,user_id,prod_id,rating,label,date,text,tag`) | `data/raw/yelpzip/` | label -1 thành 1 (bị lọc), 1 thành 0 |
| `metadata` + `reviewContent` (TSV, không header) | `data/raw/<dataset>/` | label -1 thành 1 (bị lọc), 1 thành 0 |
| một file `.csv` | `data/raw/<dataset>/` | ánh xạ cột qua `drm.raw_loaders.load_csv(columns=...)` |

Sau đó chạy:

```bash
python scripts/ingest_raw.py
python scripts/ingest_raw.py --dataset yelpnyc --raw data/raw/yelpnyc --out data/interim/yelpnyc
```

Kết quả: `data/interim/<dataset>/reviews.parquet`, `snapshots.parquet` và báo cáo
`reports/data_quality_<dataset>.md` (đủ trường hay không, tỷ lệ null, phân bố nhãn, trùng lặp, % user < 3 review, theo năm).
Dòng thiếu khóa/ngày/nhãn hoặc trùng `review_id` bị loại và được ghi lại trong báo cáo.
