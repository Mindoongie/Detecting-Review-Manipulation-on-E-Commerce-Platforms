# Báo cáo kiểm tra dữ liệu thô — yelpzip

## Tổng quan

| Chỉ số | Giá trị |
|---|---|
| Số review | 608,458 |
| Số user | 260,239 |
| Số sản phẩm | 5,044 |
| Khoảng thời gian | 2004-10-20 → 2015-01-10 |
| Tỷ lệ bị lọc (label=1) | 13.22% |
| Review text rỗng | 0 |
| Độ dài text trung vị (ký tự) | 462 |
| Dòng có text trùng hoàn toàn | 2,342 |
| Dòng trùng (user, product, ngày) | 0 |
| % user có < 3 review | 80.78% |
| % review do user < 3 review viết | 41.15% |
| Bậc user: trung vị / max | 1 / 197 |
| Bậc sản phẩm: trung vị / max | 33 / 7,378 |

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
| 1 | 528,019 |
| -1 | 80,439 |

## Phân bố số sao

| rating | Số dòng |
|---|---|
| 1 | 35,595 |
| 2 | 42,982 |
| 3 | 83,117 |
| 4 | 217,400 |
| 5 | 229,364 |

## Theo năm

| Năm | Số review | Tỷ lệ bị lọc |
|---|---|---|
| 2004 | 3 | 0.00% |
| 2005 | 427 | 9.84% |
| 2006 | 2,252 | 5.99% |
| 2007 | 7,536 | 6.44% |
| 2008 | 16,781 | 8.69% |
| 2009 | 31,905 | 11.79% |
| 2010 | 54,566 | 12.34% |
| 2011 | 80,210 | 14.72% |
| 2012 | 97,883 | 14.61% |
| 2013 | 131,214 | 14.00% |
| 2014 | 180,659 | 12.66% |
| 2015 | 5,022 | 9.44% |
