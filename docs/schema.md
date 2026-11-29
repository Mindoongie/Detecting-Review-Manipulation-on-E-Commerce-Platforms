# Schema bảng trung gian (chốt GĐ1, TV1)

Định dạng: **Parquet** (mặc định, giữ kiểu dữ liệu) hoặc CSV UTF-8 (dự phòng). Luôn đọc/ghi qua
`drm.io.read_table / write_table` để được ép kiểu và kiểm schema tự động. Định nghĩa gốc ở `src/drm/schema.py`.

## Khóa chung

| Khóa | Kiểu | Ghi chú |
|---|---|---|
| `review_id` | string | khóa chính review. Bộ metadata (YelpNYC/Zip) không có id gốc nên sinh `<dataset>_<số thứ tự>` |
| `user_id` | string | |
| `product_id` | string | YelpChi gộp nhà hàng và khách sạn nên có tiền tố `res_` / `hotel_` |
| `snapshot_id` | string | `YYYY-MM-DD` của ngày cutoff |
| `group_id` | string | duy nhất toàn dự án, nên đặt `<method>_<snapshot_id>_<stt>`, vd `fpg_2011-06-05_00017` |

## Bảng

**`reviews`** (TV1 xuất): `review_id, user_id, product_id, timestamp (ngày, 00:00), rating (Int8 1–5), text (gốc, chưa làm sạch), label (1 = filtered, 0 = recommended), label_raw, dataset`.
Nhãn Yelp là nhãn của bộ lọc, tức *nhãn gần đúng*.

**`snapshots`** (TV1 xuất): `snapshot_id, cutoff, prev_cutoff, n_observed, n_batch`. Xem `docs/snapshot.md`.

**Nhóm ứng viên** (TV2 xuất từ FP-Growth; TV5 dùng cùng schema cho nhóm bơm giả lập với `method='synthetic'`).
Lưu dạng *dài*, không lưu list trong ô:

| Bảng | Khóa | Cột |
|---|---|---|
| `groups` | `group_id` | `snapshot_id, method, size, support` |
| `group_members` | `(group_id, user_id)` | |
| `group_products` | `(group_id, product_id)` | |
| `group_reviews` | `(group_id, review_id)` | review của thành viên trên sản phẩm chung, dùng để gộp `max/mean/count` về cấp review |

Nhóm tính tại snapshot nào thì chỉ được dùng dữ liệu `<=` cutoff của snapshot đó.

**Đặc trưng**: mỗi module một file `features_<module>.parquet`, khóa `(snapshot_id, review_id)`,
chỉ chứa review thuộc lô của snapshot đó (mỗi review đúng 1 dòng). Tiền tố cột:

| Tiền tố | Người phụ trách |
|---|---|
| `raw_` | TV5, đặc trưng thô B0 |
| `pair_`, `fpg_` | TV2, đồng đánh giá theo cặp (B2) và nhóm FP-Growth (B3) |
| `txt_`, `gcs_` | TV3, văn bản cá nhân và tương đồng nội dung nhóm |
| `beh_`, `tmp_` | TV4, hành vi cá nhân (B1) và burst/GTW/GD/GETF |
| `prd_` | thống kê sản phẩm |

Cấm cột `label`, `label_raw` trong bảng đặc trưng (bị `validate` chặn). Review không thuộc nhóm nào:
để giá trị đặc trưng nhóm là NaN/0 **kèm cờ** `<prefix>has_group = 0` ("không có bằng chứng nhóm").
