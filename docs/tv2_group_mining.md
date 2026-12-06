# TV2 · GĐ2 — Đồng đánh giá theo cặp (B2) và khai phá nhóm (B3)

- Code: `src/rmd/tv2/pairs.py` (B2), `src/rmd/tv2/mining.py` (B3), dùng giao dịch của `src/rmd/tv2/transactions.py` (GĐ1)
- Pipeline gọi `rmd.tv2.pairs` trực tiếp, và gọi bộ khai phá qua `drm/stages/groups.py`. Hợp đồng dữ liệu không đổi.
- Tham số: mục `stages.groups` trong `configs/pipeline.yaml` và mục `mining` trong `configs/default.yaml`
- Chạy riêng phần TV2 trên dữ liệu thật: `python scripts/tv2_stage2_run.py`. Kết quả ghi vào `outputs/tv2_stage2/<dataset>/`, báo cáo ở [`reports/tv2_stage2_yelpzip.md`](../reports/tv2_stage2_yelpzip.md).
- Kiểm thử: `tests/test_tv2_mining.py`. Ngoài ra `tests/test_pipeline_stage2.py` kiểm tra rò rỉ và khả năng tìm lại nhóm cài trên dữ liệu giả.

> Mọi tham số được chọn theo kích thước dữ liệu và tài nguyên chạy. Nhãn chỉ dùng để mô tả.

---

## 1. B2 — Đặc trưng đồng đánh giá theo cặp

Đặc trưng được tính tại snapshot của review `r = (u, p)` và chỉ dùng review đã quan sát đến mốc cắt.

| Cột | Ý nghĩa |
| :--- | :--- |
| `pair_n_coreviewers` | Số user khác đã review `p` |
| `pair_max_common_other` | Số sản phẩm chung **ngoài `p`** lớn nhất giữa `u` và một co-reviewer |
| `pair_max_jaccard` | Jaccard đồng đánh giá lớn nhất: `common / \|P(u) ∪ P(v)\|`, **chỉ tính khi `common ≥ 2`** |
| `pair_mean_top5_jaccard` | Trung bình 5 Jaccard lớn nhất (nếu thiếu thì tính là 0) |
| `pair_n_common_ge2`, `pair_n_common_ge3` | Số co-reviewer có chung ≥ 2 hoặc ≥ 3 sản phẩm với `u` |

**Thay đổi so với bản tham chiếu: Jaccard chỉ tính khi hai user có chung ít nhất 2 sản phẩm.**

- Một cặp chỉ chung đúng sản phẩm `p` thì không phải bằng chứng đồng đánh giá. Thế nhưng nếu cả hai user mới chỉ có 1 review, Jaccard của họ là 1/1 = 1.
- Trên YelpZip có 67% user chỉ có 1 review. Vì vậy với bản cũ, `pair_max_jaccard` có trung vị 0.667 và p75 bằng 1.0. Đặc trưng khi đó gần như chỉ đo "sản phẩm này có user mới khác" và trùng với thông tin của B1.
- Bản mới có trung vị 0.19 và p90 0.667. Các cột khác giữ nguyên.

## 2. B3 — Khai phá nhóm

### 2.1 Vì sao không dùng FP-Growth/FP-Max của mlxtend

Đo trên YelpZip, toàn bộ dữ liệu (7,874 giao dịch, 4,880 user đủ điều kiện), `min_support = 3`:

| Cách chạy | Thời gian một mốc | Vấn đề |
| :--- | :--- | :--- |
| mlxtend FP-Growth, `max_len = 3` | 321 s | Liệt kê mọi tập con. Một nhóm 29 user có khoảng 2^29 tập con, nên không thể bỏ `max_len` |
| mlxtend FP-Max, `max_len = 15` (bản tham chiếu) | 24 s | **Cắt nhóm thật**: 7 nhóm có 16–29 user bị thay bằng một tập con 15 user tùy ý |
| mlxtend FP-Max, `max_len = 20` | 15 s | Vẫn cắt các nhóm 21–29 user |
| **LCM tập đóng (`rmd.tv2.mining`)** | **0.24 s** | Không cắt nhóm và cho kết quả chính xác |

Thêm một vấn đề nữa: FP-Max chỉ giữ tập **tối đại**, nên mất support của nhóm con. Ví dụ, một cặp user cùng xuất hiện trong 9 giao dịch nhưng nằm trong một nhóm lớn có support 3. FP-Max chỉ giữ nhóm lớn, và bằng chứng "9 giao dịch" của cặp đó biến mất.

### 2.2 Thuật toán

Thuật toán liệt kê các **tập phổ biến đóng** theo kiểu LCM (Uno et al., 2004):

- Duyệt theo chiều sâu, mở rộng có bảo toàn tiền tố trên danh sách giao dịch của từng user.
- Mỗi bước nhảy thẳng tới **bao đóng** của tập hiện tại, nên không bao giờ liệt kê các tập con không đóng.

Một nhóm là tập đóng khi thêm bất kỳ user nào vào cũng làm giảm support. Tập tối đại, tức kết quả FP-Max khi không cắt `max_len`, lấy được bằng cách lọc từ các tập đóng. Hai lựa chọn này được chọn qua tham số `itemsets: closed | maximal`.

Kiểm chứng tính đúng:

- Trên 300 bộ giao dịch ngẫu nhiên, kết quả trùng hoàn toàn với vét cạn và mlxtend, cho cả tập đóng lẫn tập tối đại.
- Trên YelpZip đến hết 2010, tập tối đại trùng đúng 44/44 nhóm với mlxtend FP-Max không cắt `max_len`.

**Chốt `itemsets: closed`.** Trên toàn bộ dữ liệu có 225 nhóm đóng và 193 nhóm tối đại. 32 nhóm chênh lệch là các nhóm con có support cao hơn nhóm chứa nó (support lên tới 10, trong khi tối đại chỉ tới 9). Số nhóm vẫn nhỏ.

Hệ quả cho các bước sau: một review có thể thuộc cả nhóm lớn lẫn nhóm con lồng bên trong. Vì vậy cần gộp theo `max`, `mean` và `count`, chứ không chỉ lấy một nhóm.

### 2.3 Giới hạn tài nguyên

| Tham số | Giá trị | Ý nghĩa |
| :--- | :--- | :--- |
| `min_support` | 3 (tuyệt đối) | Số giao dịch chung tối thiểu. Truyền thẳng dạng số nguyên, không đổi sang tỷ lệ |
| `min_size` | 2 | Số user tối thiểu của một nhóm |
| `max_len` | 50 | Nhóm lớn hơn bị loại và được đếm vào `n_over_max_len`. Nhóm lớn nhất trên YelpZip có 29 user. LCM không liệt kê tập con nên không cần đặt nhỏ |
| `max_groups` | 500 / mốc | Giữ các nhóm có support cao nhất, sau đó ưu tiên nhóm lớn. Trên YelpZip chưa mốc nào chạm trần này |
| `time_budget_s` | 120 / mốc | |
| `max_rss_mb` | 4096 | |
| `max_itemsets` | 200,000 / mốc | |

Khi vượt bất kỳ giới hạn nào trong ba giới hạn cuối, quá trình khai phá **dừng hẳn** và báo lỗi `MiningBudgetExceeded`, chứ không trả về kết quả cắt dở. Lý do: nếu cắt theo thời gian, kết quả sẽ phụ thuộc tốc độ máy và không tái lập được. Cách xử lý khi gặp lỗi là tăng `min_support` hoặc giảm `max_tx_size`.

### 2.4 Gộp về cấp review

Review `r = (u, p)` thuộc lô có mốc ra quyết định `T_k`. Nó được gắn với nhóm G khi phiên bản mới nhất của G có `mined_through ≤ T_k`, có `u` là thành viên và có `p` trong danh sách sản phẩm hỗ trợ. Đây là giao thức của TV1, không đổi.

| Cột | Quy tắc gộp |
| :--- | :--- |
| `fpg_has_group` | Bằng 1 nếu review được gắn ít nhất một nhóm. Bằng 0 nghĩa là "không có bằng chứng nhóm", và mọi cột `fpg_*` khác cũng bằng 0 |
| `fpg_group_count` | count: số nhóm được gắn |
| `fpg_max_size`, `fpg_mean_size` | max / mean của Group Size (số user) |
| `fpg_max_support`, `fpg_mean_support` | max / mean của Group Support (số giao dịch sản phẩm × cửa sổ chung) |
| `fpg_max_n_products`, `fpg_mean_n_products` | max / mean của số sản phẩm khác nhau trong nhóm |

`fpg_mean_*` là cột **mới**. Các cột `fpg_*` cũ giữ nguyên tên và ý nghĩa.

## 3. Kết quả trên YelpZip

Xem bảng đầy đủ ở `reports/tv2_stage2_yelpzip.md`. Kết quả chạy theo mốc tuần trên toàn bộ dữ liệu:

- **Khai phá:** 509 mốc tuần, tổng 330 s, mốc chậm nhất 1.5 s, peak RSS 437 MB. Không mốc nào vượt giới hạn. Riêng bộ khai phá chỉ mất 27 s; phần còn lại là dựng giao dịch lại ở mỗi mốc.
  - So sánh: bản tham chiếu (mlxtend FP-Max, `max_len = 15`) trên cùng 509 mốc mất **1,096 s**, mốc chậm nhất 29.5 s, và ở các mốc cuối nhóm lớn nhất bị cắt còn đúng 15 user.
  - Hai lần chạy có lúc chạy song song trên cùng máy, nên con số chỉ dùng để so sánh độ lớn.
- **Nhóm:** 404 phiên bản nhóm, 296 nhóm khác nhau, 346 user. Ở mốc cuối có 225 nhóm đang hiệu lực. Group Size có trung vị 2 và lớn nhất 29. Support có trung vị 3 và lớn nhất 10.
- **Độ phủ:** chỉ **1.09%** số review (738 review) có bằng chứng nhóm. Con số này thấp hơn nhiều so với cận trên 43% ở GĐ1, vì cận trên chỉ yêu cầu user xuất hiện trong ≥ 3 giao dịch nhiều user, còn một nhóm cần ≥ 2 user **cùng** xuất hiện trong ≥ 3 giao dịch.
- **Mô tả theo nhãn:** tỷ lệ bị lọc là 25.88% trong các review có nhóm và 15.17% trong các review không có nhóm. Chỉ 1.85% số review bị lọc có bằng chứng nhóm.
- **B2:** chạy 17 s. **Gộp B3 về review** (gồm cả GCS tham chiếu): 50 s.

## 4. Lưu ý cho các thành viên khác

- **TV4:** dạng phiên bản nhóm giữ nguyên (`group_id, user_ids, product_ids, mined_through, support`). Có hai khác biệt so với lần chạy với bản tham chiếu:
  - Các nhóm lớn giờ có đủ thành viên (tới 29 user).
  - Có nhóm lồng nhau, nên một review có thể thuộc nhiều nhóm.
  - Cần chạy lại GTW/GD/GETF trên `outputs/tv2_stage2/yelpzip/group_versions.json`, hoặc chạy lại pipeline.
- **TV5:** cột B3 có thêm `fpg_mean_size`, `fpg_mean_support`, `fpg_mean_n_products`. Với độ phủ 1.09%, mức cải thiện của B3 so với B2 nên được báo cáo **tách riêng** trên phần review có nhóm. Nếu chỉ báo cáo chung toàn tập thì mức cải thiện sẽ gần như không thấy.
- **TV1:** `configs/pipeline.yaml` đã đổi `max_len` từ 15 thành 50 và thêm `itemsets`, `time_budget_s`, `max_rss_mb`, `max_itemsets`. `drm/pipeline.py` truyền các khóa này sang `MiningConfig`. Bảng `groups` giờ ghi `method = lcm_closed`.

## 5. Giới hạn và việc cho GĐ3

- **Nhóm lớn có support thấp cần được xem xét kỹ.** 10 nhóm lớn nhất (15–29 user) đều chỉ có support 3–4. Đó có thể là cấu kết, nhưng cũng có thể là sự kiện ăn uống hoặc khách cùng sở thích. Kết quả phải được gọi là *"nhóm đáng ngờ / cần xem xét"*. Phần trực quan hóa ở GĐ4 nên lấy các nhóm này làm ví dụ.
- **Thời gian dựng giao dịch chiếm khoảng 90% thời gian khai phá**, vì giao dịch được dựng lại từ đầu ở mỗi mốc. Khi chạy YelpNYC ở GĐ3 (đo khả năng mở rộng), nên dựng giao dịch tăng dần theo mốc. Thuật toán khai phá không phải nút thắt.
- **Coverage, độ nhạy `min_support`, và so sánh nhóm ít / nhiều lịch sử** thuộc việc của TV2 ở GĐ3. `mining_stats.csv` đã ghi sẵn thời gian và RAM của từng mốc để làm việc này.
