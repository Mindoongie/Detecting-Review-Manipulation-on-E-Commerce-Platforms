# Báo cáo kiểm tra dữ liệu thô — yelpzip

## Tổng quan

| Chỉ số | Giá trị |
|---|---|
| Số review | 67,413 |
| Số user | 32,845 |
| Số sản phẩm | 200 |
| Khoảng thời gian | 2005-02-15 → 2015-01-10 |
| Tỷ lệ bị lọc (label=1) | 15.29% |
| Review text rỗng | 0 |
| Độ dài text trung vị (ký tự) | 465 |
| Dòng có text trùng hoàn toàn | 337 |
| Dòng trùng (user, product, ngày) | 0 |
| % user có < 3 review | 82.80% |
| % review do user < 3 review viết | 48.17% |
| Bậc user: trung vị / max | 1 / 102 |
| Bậc sản phẩm: trung vị / max | 251 / 2,109 |

## Trường bắt buộc

| Trường | Có | Tỷ lệ null |
|---|---|---|
| `review_id` | ✅ | 0.00% |
| `user_id` | ✅ | 0.00% |
| `product_id` | ✅ | 0.00% |
| `timestamp` | ✅ | 0.00% |
| `text` | ✅ | 0.00% |
| `label` | ✅ | 0.00% |

## Nhãn gốc

| label_raw | Số dòng |
|---|---|
| 1 | 57,107 |
| -1 | 10,306 |

## Phân bố số sao

| rating | Số dòng |
|---|---|
| 1 | 4,317 |
| 2 | 5,745 |
| 3 | 9,241 |
| 4 | 23,243 |
| 5 | 24,867 |

## Theo năm

| Năm | Số review | Tỷ lệ bị lọc |
|---|---|---|
| 2005 | 38 | 7.89% |
| 2006 | 160 | 5.62% |
| 2007 | 831 | 7.58% |
| 2008 | 2,211 | 9.14% |
| 2009 | 4,191 | 14.51% |
| 2010 | 7,589 | 15.22% |
| 2011 | 9,797 | 15.54% |
| 2012 | 11,255 | 16.49% |
| 2013 | 14,427 | 16.50% |
| 2014 | 16,316 | 14.72% |
| 2015 | 598 | 17.89% |
