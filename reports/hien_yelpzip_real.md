# Hiền — Kết quả giai đoạn 1 và 2 trên dữ liệu thật YelpZip

Ngày chạy: 06/12/2026. Đầu vào: `data/raw/yelpzip/yelpzip_sub.csv`,
67.413 review. SHA-256:
`d0a8810a982c3a0823f1e707fe13b58d2c38ca57c46206d150cc9a1cfcaa2d95`.
Ingest đã tạo `data/interim/yelpzip/reviews.parquet` và 478 mốc snapshot tuần.
Không có dòng bị loại trong lần ingest này; báo cáo dữ liệu khớp bản TV1.

## Phạm vi hoàn thành

Đã chạy chuẩn hóa timestamp, EDA Train, đặc trưng hành vi cá nhân B1,
burst và GTW/GD/GETF trên Train/Validation. Nhóm ứng viên được tạo bằng bản
**FP-Max tham chiếu của TV1** trên định nghĩa giao dịch của TV2; chưa thay thế
bản FP-Growth chính thức của Cúc. Chưa huấn luyện/chấm B3 hoặc làm Ablation.

| Tập | Review | Khoảng ngày |
|---|---:|---|
| Train | 47.249 | 15/02/2005–06/10/2013 |
| Validation | 10.058 | Sau 06/10/2013 đến 01/06/2014 |
| Test giữ lại | 10.106 | Sau 01/06/2014 |

Dùng hàm chia tập TV5, tỷ lệ mục tiêu 70/15/15, căn ranh giới tuần.
Test chỉ được phân định ID/thời gian; **không trích feature, không huấn luyện,
không chấm mô hình trên Test**. EDA thời gian chỉ chạy trên Train.

## Giai đoạn 1: thời gian và hành vi cá nhân

- Train có 22.284 user và 199 sản phẩm.
- Ngày có nhiều review nhất: **08/07/2013 — 65 review**.
- Tuần bắt đầu **19/08/2013 — 334 review**, cao nhất Train.
- Số review thiếu lịch sử user trước ngày đăng: Train 26.817, Validation 6.040.
  Con số này đếm review, không phải user; nhiều review cùng ngày đầu của một
  user đều không nhìn thấy nhau theo giao thức lịch sử cá nhân.
- Số review thiếu lịch sử sản phẩm: Train 229, Validation 1.

Biểu đồ: [Train theo ngày/tuần](../outputs/hien_real/train_temporal_eda.png).
Mật độ review tăng rõ về cuối Train. Không suy ra thao túng chỉ từ xu hướng
tăng này. Cửa sổ cuối cùng và tuần đầu phải được đọc theo mốc quan sát.

Bảng cá nhân giữ lịch sử `< ngày review`, gồm số review/sản phẩm đã đánh giá,
tần suất 7 ngày, tuổi quan sát, khoảng cách lần trước, thống kê rating,
độ lệch rating với lịch sử sản phẩm và cờ thiếu dữ liệu.
Đây là các feature bảo thủ vẫn có sẵn khi chấm cuối tuần, không phải toàn bộ B1.

## Giai đoạn 2: giao thức tuần và kết quả

Lần chạy giao thức cũ (chấm ngay khi review xuất hiện, nhóm phải có từ trước)
cho **0 review được gắn nhóm** trên cả Train/Validation. Điều kiện phải là
thành viên nhóm trên sản phẩm hỗ trợ, đồng thời review phải đến sau khai phá,
làm bằng chứng nhóm không tới được các review đã hình thành nhóm.
Bản audit được giữ tại `outputs/hien_real/strict_protocol_audit/`.

Đã bổ sung `--weekly` để khớp quyết định cuối tuần trong giao thức chung:

- Quyết định ở Chủ nhật 23:59:59.999 UTC, dùng sự kiện và nhóm đã có đến mốc đó.
- Review trong tuần có thể nhận nhóm tìm được ở snapshot Chủ nhật đó.
- Không gán nhóm tìm ở tuần sau cho review tuần trước.
- Burst xét 7 cửa sổ ngày đã hoàn thành trong tuần, giữ tín hiệu mạnh nhất
  theo sản phẩm để không bỏ qua burst đầu tuần. Không xem thời gian sau mốc chấm.
- Review không có nhóm vẫn có hàng feature, cờ `no_group_evidence=1`.

Giữ nguyên cấu hình: τ=30 ngày, β=180 ngày; burst W=1 ngày, 7 cửa sổ nền,
tối thiểu 3 review, ngưỡng μ+3σ. Không chọn các ngưỡng này theo nhãn Validation.
Khai phá nhóm theo tuần: giao dịch sản phẩm–28 ngày, support tối thiểu 3,
tối đa 500 nhóm/mốc, max_len=15, tối thiểu 60 ngày lịch sử.
Tổng **1.998 phiên bản nhóm** (bao gồm thay đổi/rút nhóm); snapshot cuối có
134 nhóm. Đây không phải 1.998 nhóm độc lập.

| Kết quả | Train | Validation |
|---|---:|---:|
| Review có bằng chứng nhóm | 318 (0,67%) | 97 (0,96%) |
| Review không có bằng chứng nhóm | 46.931 | 9.961 |
| Review được gắn cờ burst | 2.618 (5,54%) | 990 (9,84%) |

Cờ burst đếm review thuộc sản phẩm–tuần có tín hiệu, **không phải số đợt
burst độc lập**, cũng không phải số review gian lận. Độ phủ nhóm còn thấp;
đây là giới hạn cần TV2/TV5 xem xét trên Validation, không loại bỏ các review
không có nhóm khỏi đánh giá.

GTW/GD/GETF được tính theo đặc tả giai đoạn 1: lấy max qua sản phẩm hỗ trợ,
gộp max/mean/count về review. GD bỏ sản phẩm thiếu người ngoài nhóm thay vì
gán trung bình đối chứng bằng 0. GETF dùng ngày review đầu tiên làm proxy
ngày sản phẩm xuất hiện. Đây là các biến thể đã ghi rõ, không phải bằng chứng
pháp lý hay nhãn cấu kết thật.

## Kiểm chứng

- 23/23 kiểm thử Node đạt, gồm chế độ tuần, ranh giới thời gian và chỉ mục sản phẩm.
- 34 kiểm thử Python liên quan schema, chia tập, baseline và tích hợp đã đạt
  (33 test ban đầu; sau thay đổi bridge, chạy lại 10 test stage2 gồm 1 test mới);
  có cảnh báo API pandas sẽ đổi trong tương lai, không có test thất bại.
- Chạy lại module nhóm trên Train riêng: kết quả Train bằng kết quả lấy từ
  lần chạy Train+Validation, sau khi bỏ cột mô tả cutoff toàn lần chạy.
- B1 Train riêng bằng B1 Train lấy từ Train+Validation trong sai số 1e-10.
- Cả hai bảng feature có 57.307 review, ID duy nhất và khớp chính xác;
  các feature số hữu hạn, không NaN/Infinity; không có ID thuộc Test.
- Biểu đồ PNG đã được kiểm tra trực quan.

Thời gian tham khảo lần đầu khai phá FP-Max khoảng 231 giây; lần chạy tuần
tính feature nhóm Train+Validation khoảng 12,6 giây, kiểm tra Train khoảng
8,4 giây. Đây là thời gian một lần chạy trên máy này, không phải thí nghiệm
Scalability hoặc Peak RAM của giai đoạn 3; lần chạy lại dùng cache nhóm.

## Bàn giao và tái lập

Môi trường: Python 3.12.10 trong `.venv`, Node.js 24.12.0. Phiên bản package
đã lưu ở `requirements-hien-lock.txt`. Không commit raw data và outputs.

```powershell
.venv/Scripts/python.exe scripts/ingest_raw.py
.venv/Scripts/python.exe scripts/run_hien_real.py
node --test
```

| File trong `outputs/hien_real/` | Dùng để |
|---|---|
| `b1_temporal_train_val.csv` | Bàn giao feature cá nhân cho Chi; ghép bằng review_id |
| `temporal_group_train_val.csv` | Feature burst/nhóm theo tuần, có split |
| `split_assignments.csv` | Ánh xạ ID vào tập và snapshot theo TV5 |
| `group_versions.jsonl` | Truy vết đầu vào nhóm tham chiếu |
| `stage2_train_val/group_temporal_features.csv` | Giải thích chỉ số nhóm theo tuần |
| `stage2_train_val/group_product_features.csv` | Giải thích chỉ số nhóm–sản phẩm |
| `stage1_train/eda.html`, `train_temporal_eda.png` | Biểu đồ thời gian Train |
| `run_summary.json` | Cấu hình, số liệu và trạng thái kiểm chứng |

Không đưa các cột ID, `split`, `decision_time`, `snapshot_cutoff` vào mô hình.
Script chạy thật sử dụng chế độ tuần mới. Cầu nối `temporal_bridge.py` đã
nhận tùy chọn `weekly`; `configs/pipeline.yaml` đã bật `stages.temporal.weekly: true`
để pipeline chung dùng đúng chế độ này. Chưa chạy huấn luyện B0–B3 toàn pipeline
trên dữ liệu thật trong nhiệm vụ TV4; có thể dùng trực tiếp bảng bàn giao.

Phần còn lại ngoài phạm vi lần chạy: thay nhóm tham chiếu bằng nhóm chính thức
của Cúc khi có, benchmark B3 của Chi, Ablation/Scalability giai đoạn 3 và
Test cuối giai đoạn 4.
