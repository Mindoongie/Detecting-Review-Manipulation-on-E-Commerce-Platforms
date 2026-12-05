# Nguồn dữ liệu thô

## Dataset đang dùng: `yelpzip` (`data/raw/yelpzip/yelpzip_sub.csv`)

Lát cắt **không trùng YelpNYC** trích từ `Yelp_Dataset.zip` bằng [`scripts/make_sub_from_zip.py`](../scripts/make_sub_from_zip.py):
**67,413 review**, **32,845 user**, **200 nhà hàng**, khoảng thời gian **2005-02-15 → 2015-01-10**, tỷ lệ bị lọc **15.29%** (10,306 fake / 57,107 real).
Đặt file vào `data/raw/yelpzip/yelpzip_sub.csv` (thư mục `data/raw/` không commit — mỗi người tự đặt file hoặc chạy `python scripts/make_sub_from_zip.py`), cột:

```
unnamed: 0,user_id,prod_id,rating,label,date,text,tag
```

- `text` là văn bản **gốc** (còn dấu câu, chữ hoa, từ phủ định).
- `label` `-1` / `tag` `fake` = bị lọc (`label = 1`); `label` `1` / `tag` `real` = recommended (`label = 0`) — loader kiểm tra hai cột khớp nhau.
- Không có `review_id` gốc: dùng `yelpzip_<số thứ tự dòng gốc>` từ cột `unnamed: 0`.
- Không chia sẵn train/test, không cân bằng nhãn, không có cột đặc trưng tính sẵn.

`configs/default.yaml` đã trỏ sẵn vào `data/raw/yelpzip`:

```bash
python scripts/ingest_raw.py                                          # -> data/interim/yelpzip/ + reports/data_quality_yelpzip.md
python scripts/run_baselines.py --config config/config_yelpzip.yaml   # B0/B1 của TV5 trên yelpzip
python scripts/run_pipeline.py --source interim --dataset yelpzip     # Pipeline B0-B3 (TV1-TV5) trên yelpzip
```

Kết quả ingest: `data/interim/yelpzip/reviews.parquet` (67,413 dòng), `snapshots.parquet` (478 mốc tuần),
báo cáo [`reports/data_quality_yelpzip.md`](../reports/data_quality_yelpzip.md).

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
| `yelpzip_sub.csv` / `yelpzip.csv` (cột `user_id,prod_id,rating,label,date,text,tag`) | `data/raw/yelpzip/` | label -1 thành 1 (bị lọc), 1 thành 0 |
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
