# Quy tắc snapshot chống rò rỉ (chốt GĐ1, TV1)

**Thời điểm ra quyết định**: hệ thống chấm điểm theo lô vào cuối mỗi kỳ (mặc định **cuối tuần, Chủ nhật**;
đặt `snapshot.freq: M` để chấm cuối tháng).

Với các mốc `t_1 < t_2 < …`:

1. **Tập đã quan sát** tại `t_k` gồm mọi review có `timestamp <= t_k`. Không module nào được đọc review có `timestamp > t_k`.
2. **Lô chấm điểm** của `t_k` gồm review có `t_{k-1} < timestamp <= t_k`. Mỗi review được chấm **đúng một lần**,
   ở mốc đầu tiên sau khi xuất hiện. Kỳ không có review được gộp vào kỳ sau.
3. Đặc trưng của review trong lô `t_k` (cá nhân, sản phẩm, cặp, nhóm, burst...) chỉ tính từ tập đã quan sát tại `t_k`.
   Ví dụ "số review của user" là số review của user có `timestamp <= t_k`, *không phải* trên toàn bộ dữ liệu.
4. Yelp chỉ có **ngày**, nên các review cùng lô có thể thấy nhau. Điều này hợp lệ, vì quyết định đưa ra lúc cuối kỳ khi cả lô đã tồn tại.
5. **Nhãn không lộ cho module đặc trưng**: `snap.observed` và `snap.batch` đã bỏ `label`, `label_raw`.
   Dùng nhãn để huấn luyện là việc của giao thức Train/Val/Test (TV5): mô hình huấn luyện ở mốc nào
   chỉ dùng nhãn của review đã quan sát tại mốc đó.
6. Mọi thứ *fit* trên dữ liệu (TF-IDF, scaler, ngưỡng...) chỉ fit trên phần Train theo giao thức của TV5.

## API (`src/drm/snapshot.py`)

| Hàm | Dùng để |
|---|---|
| `build_snapshots(reviews, freq)` | bảng các mốc cắt (schema `snapshots`) |
| `iter_snapshots(reviews, freq)` | duyệt `Snapshot(snapshot_id, cutoff, prev_cutoff, observed, batch)` |
| `compute_by_snapshot(reviews, fn, freq)` | chạy `fn(snap)` ở từng mốc, ghép kết quả và **tự kiểm rò rỉ** |
| `check_features_no_future(features, reviews, snapshots)` | kiểm một bảng đặc trưng có sẵn |
| `observed_view / batch_view(reviews, cutoff, ...)` | lấy view tại một mốc tùy ý |

`check_features_no_future` báo `LeakageError` khi: có cột nhãn; có review được chấm ở mốc *trước* khi nó xuất hiện;
review bị chấm ở mốc muộn hơn lô của nó; hoặc một review bị chấm nhiều lần.

**Hiệu năng**: tính lại từ đầu ở mỗi mốc tuần tốn O(n × số mốc). Với YelpChi (~67k review) vẫn chấp nhận được;
với YelpNYC nên tính tăng dần (cộng dồn thống kê theo lô), nhưng kết quả vẫn phải qua `check_features_no_future`.
Module loader kiểm tra rò rỉ tự động ở mức pipeline là việc của TV1 ở GĐ2.
