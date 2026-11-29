# Nguồn dữ liệu thô

## YelpChi (dataset đầu tiên)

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
