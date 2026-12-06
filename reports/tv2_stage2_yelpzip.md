# TV2 · GĐ2 — B2 đồng đánh giá theo cặp và B3 khai phá nhóm — yelpzip

- Dữ liệu: 67,413 review, 32,845 user, 200 sản phẩm
- Giao dịch: `product_window`, cửa sổ 28 ngày, `min_support` = 3 giao dịch, trần 200 user
- Khai phá: tập **closed** (LCM, `rmd.tv2.mining`), mốc `W`, `min_size` = 2, `max_len` = 50, `max_groups` = 500/mốc, giới hạn 120s, 4096 MB, 200,000 tập mỗi mốc
- Kiểm tra: bảng đặc trưng đúng cấu trúc, không có cột nhãn; 404 phiên bản nhóm qua `check_group_versions` (mọi thành viên đã review mọi sản phẩm hỗ trợ trước mốc khai phá).

## Thời gian và tài nguyên

| Bước | Số mốc | Tổng (s) | Riêng bộ khai phá (s) | Mốc chậm nhất (s) | Peak RSS (MB) |
|---|---|---|---|---|---|
| Khai phá nhóm (mọi mốc) | 509 | 330.2 | 26.8 | 1.48 | 437 |
| B2 đặc trưng cặp |  | 17.0 |  |  |  |
| B3 gộp về review (fpg_ + gcs_ tham chiếu) |  | 50.4 |  |  |  |

`Tổng` của bước khai phá gồm cả dựng giao dịch ở mỗi mốc; `Riêng bộ khai phá` là phần LCM.
Không mốc nào vượt giới hạn. Nhóm vượt `max_len`: 0. Mốc chạm trần `max_groups`: 0.

## Nhóm ứng viên

- 404 phiên bản nhóm, 296 nhóm khác nhau, 346 user từng thuộc nhóm.
- Ở mốc cuối có 225 nhóm đang hiệu lực. Group Size: trung vị 2, p90 6, max 29. Group Support (số giao dịch chung): trung vị 3, max 10. Số sản phẩm của nhóm: trung vị 3, max 10.

Phân phối Group Size ở mốc cuối:

| Size | Số nhóm |
|---|---|
| 2 | 162 |
| 3 | 17 |
| 4 | 12 |
| 5 | 7 |
| 6 | 5 |
| 7 | 2 |
| 8 | 4 |
| 9 | 2 |
| 10 | 1 |
| 13 | 1 |
| 14 | 2 |
| 15 | 1 |
| 16 | 2 |
| 18 | 1 |
| 20 | 1 |
| 21 | 2 |
| 22 | 1 |
| 25 | 1 |
| 29 | 1 |

10 nhóm lớn nhất ở mốc cuối:

| group_id | Size | Support | Số sản phẩm |
|---|---|---|---|
| fpg_f74e2c9e766b | 29 | 3 | 3 |
| fpg_4a85dd4fe41c | 25 | 3 | 3 |
| fpg_61decc609192 | 22 | 3 | 3 |
| fpg_d79de94b6f3f | 21 | 3 | 3 |
| fpg_dd2eeb58310f | 21 | 3 | 3 |
| fpg_613b44c1ee8e | 20 | 4 | 4 |
| fpg_e297ead414ea | 18 | 3 | 3 |
| fpg_f6d344f28c2f | 16 | 4 | 4 |
| fpg_dd50fb1ae482 | 16 | 3 | 3 |
| fpg_451da8a26a3f | 15 | 3 | 3 |

## Bằng chứng nhóm ở cấp review

- Review có `fpg_has_group = 1`: 738 / 67,413 (1.09%). Các review còn lại mang cờ "không có bằng chứng nhóm" (mọi `fpg_*` = 0).
- Quy tắc gộp: `fpg_group_count` (count), `fpg_max_*` và `fpg_mean_*` cho Group Size, Group Support và số sản phẩm của các nhóm chứa (user, sản phẩm) của review, theo phiên bản mới nhất có `mined_through` <= mốc ra quyết định.

- Mô tả theo nhãn (không dùng để chọn tham số): tỷ lệ bị lọc trong review có nhóm 25.88%, không có nhóm 15.17%; review bị lọc có nhóm 1.85%.

## Phân phối đặc trưng

| Cột | mean | 50% | 90% | 99% | max |
|---|---|---|---|---|---|
| pair_n_coreviewers | 283.957 | 172.0 | 637.0 | 1800.0 | 2108.0 |
| pair_max_common_other | 1.736 | 1.0 | 5.0 | 14.0 | 37.0 |
| pair_max_jaccard | 0.246 | 0.19 | 0.667 | 1.0 | 1.0 |
| pair_mean_top5_jaccard | 0.173 | 0.112 | 0.447 | 1.0 | 1.0 |
| pair_n_common_ge2 | 26.44 | 4.0 | 66.0 | 373.0 | 908.0 |
| pair_n_common_ge3 | 6.113 | 0.0 | 18.0 | 87.0 | 294.0 |
| fpg_has_group | 0.011 | 0.0 | 0.0 | 1.0 | 1.0 |
| fpg_group_count | 0.017 | 0.0 | 0.0 | 1.0 | 9.0 |
| fpg_max_size | 0.048 | 0.0 | 0.0 | 2.0 | 29.0 |
| fpg_mean_size | 0.042 | 0.0 | 0.0 | 2.0 | 29.0 |
| fpg_max_support | 0.038 | 0.0 | 0.0 | 3.0 | 10.0 |
| fpg_mean_support | 0.036 | 0.0 | 0.0 | 3.0 | 10.0 |
| fpg_max_n_products | 0.038 | 0.0 | 0.0 | 3.0 | 10.0 |
| fpg_mean_n_products | 0.036 | 0.0 | 0.0 | 3.0 | 10.0 |
| gcs_max_group_sim | 0.003 | 0.0 | 0.0 | 0.076 | 0.594 |
| gcs_mean_group_sim | 0.002 | 0.0 | 0.0 | 0.073 | 0.594 |
| gcs_max_sim_to_members | 0.003 | 0.0 | 0.0 | 0.056 | 1.0 |
| gcs_n_member_reviews | 0.042 | 0.0 | 0.0 | 1.0 | 32.0 |
