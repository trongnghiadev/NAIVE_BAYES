# Phân tích bổ trợ: lựa chọn đặc trưng, bộ đặc trưng và nhóm biến nghi ngờ

Các phân tích này giải thích hành vi của mô hình. Chúng không thay đổi danh sách ứng viên của mô hình cuối, vốn đã được cố định trước khi chạy nested CV.

## 1. Lựa chọn đặc trưng (M8)

### Phương pháp

Mutual Information giữa đặc trưng đã rời rạc hóa X và nhãn Y đo mức giảm bất định về Y khi biết X:

$$I(X;Y)=\sum_{x,y}p(x,y)\log\frac{p(x,y)}{p(x)p(y)}$$

Tiêu chí này xét từng biến riêng lẻ nên không nhận ra hai biến lặp thông tin. mRMR xử lý điểm đó bằng cách chọn tham lam: mỗi bước lấy biến có I(X;Y) trừ trung bình I(X; các biến đã chọn) lớn nhất. Biên khoảng, bảng đếm và thứ hạng đều được tính lại trong phần học của từng fold.

M8 giữ nguyên nhánh và α của M7 (equal-frequency 3 khoảng, log₁₀ α = 3,987), nên chỉ khác M7 ở số biến. Hai phiên bản khác được chạy kèm: α tối ưu lại cho từng k, và 10 khoảng với α = 1. α của M8 và của phiên bản tối ưu lại được chọn trên chính 5 fold dùng để chấm, nên lạc quan như M7.

### Kết quả

**Bảng 1. Macro-F1 / Log Loss theo số biến k, trung bình 5 fold**

| Phiên bản | Cách chọn | k = 10 | k = 20 | k = 30 | k = 40 | 58 biến |
|---|---|---|---|---|---|---|
| **M8**: 3 khoảng, α của M7 | MI | 0,606 / 0,653 | 0,626 / 0,642 | **0,628 / 0,641** | 0,623 / 0,641 | 0,618 / 0,642 |
| | mRMR | 0,601 / 0,663 | 0,589 / 0,656 | 0,613 / 0,644 | 0,610 / 0,642 | |
| 3 khoảng, α tối ưu theo k | MI | 0,610 / 0,651 | 0,631 / 0,641 | 0,629 / 0,641 | 0,623 / 0,641 | 0,618 / 0,642 |
| | mRMR | 0,637 / 0,638 | 0,639 / 0,634 | 0,635 / 0,635 | 0,632 / 0,636 | |
| 10 khoảng, α = 1 | MI | 0,630 / 0,752 | 0,648 / 0,771 | 0,643 / 0,834 | 0,646 / 0,868 | 0,647 / 0,885 |
| | mRMR | 0,638 / 0,638 | 0,650 / 0,642 | 0,651 / 0,668 | 0,652 / 0,742 | |

![Ảnh hưởng của số biến](../results/bo_tro/m8_so_bien.png)

**Hình 1. Macro-F1 và Log Loss theo số biến.**

Áp dụng quy tắc chọn chung, M8 dùng **k = 30**. So với M7, Macro-F1 tăng 0,010 ở cả 5 fold và Log Loss giảm 0,001 ở 4/5 fold. Mức tăng này chỉ bù một phần những gì M7 đã mất khi tối ưu α: M8 vẫn kém M6 không tối ưu α (0,641).

**Chọn biến chủ yếu làm mô hình bớt quá tự tin.** Với 10 khoảng và α = 1, giảm từ 58 xuống 20 biến theo mRMR làm Log Loss giảm từ 0,885 xuống 0,642, trong khi Macro-F1 gần như không đổi. Naive Bayes nhân bằng chứng của các biến như thể chúng độc lập, nên mỗi biến lặp thông tin làm log-odds phóng đại thêm. Bỏ biến lặp có tác dụng gần giống Temperature Scaling (Log Loss 0,627), nhưng đạt được ngay từ mô hình.

**mRMR tốt hơn MI khi α phù hợp.** Ở 10 khoảng với α = 1, mRMR có Macro-F1 cao hơn MI ở mọi k. Danh sách biến (tính với 3 khoảng) gợi ý lý do: MI đưa cả ba biến `self_reference_*` và ba biến `kw_*` vào mười biến đầu dù chúng lặp thông tin của nhau; mRMR giữ `kw_avg_avg`, `self_reference_min_shares` rồi chuyển sang `is_weekend` và các cờ chủ đề. Với α của M7, mRMR lại kém: α = 10^3,99 là giá trị tối ưu cho 58 biến lặp nhiều, còn với ít biến ít lặp thì α tối ưu nhỏ hơn hẳn (10^2,57 khi k = 10).

mRMR với 20–40 biến có Macro-F1 cao hơn 58 biến 0,004–0,005 trên kiểm định chéo. Kết quả này được tìm thấy khi khảo sát nhiều cấu hình trên cùng dữ liệu và không nằm trong danh sách ứng viên đã khóa, nên chỉ được ghi nhận như một hướng phát triển.

**Biến quan trọng nhất theo MI**, ổn định trên cả 5 fold: `kw_avg_avg`, `kw_max_avg`, `self_reference_min_shares`, `self_reference_avg_sharess`, `data_channel_is_world`, `is_weekend`. Bốn biến đầu đều thuộc nhóm 12 biến được xét ở phần 3.

## 2. Bộ đặc trưng FS0, FS1, FS2 (A1)

FS1 thêm bốn cờ cho bài không có nội dung và mã âm. FS2 bỏ `is_weekend` và ba biến trùng (|r| > 0,9), gộp chủ đề và ngày đăng thành hai biến danh nghĩa. Mô hình Gaussian không nhận biến danh nghĩa nên M3 dùng một biến thể của FS2 giữ nguyên các cột 0/1.

**Bảng 2. Macro-F1 / ROC-AUC trung bình 5 fold**

| Mô hình | FS0 (58 biến) | FS1 (62 biến) | FS2 (47 biến; M3: 58) |
|---|---|---|---|
| M3 | 0,618 / 0,682 | 0,628 / 0,681 | 0,635 / 0,683 |
| M6, 3 khoảng | 0,641 / 0,690 | 0,640 / 0,691 | 0,637 / 0,683 |
| M6, 10 khoảng | 0,647 / 0,702 | 0,646 / 0,701 | 0,644 / 0,695 |
| M6, 10 khoảng + Temperature | 0,647 / 0,702 | 0,646 / 0,701 | 0,644 / 0,695 |
| M11 | 0,647 / 0,696 | 0,646 / 0,696 | 0,642 / 0,693 |

Với nhánh Categorical và Mixed, **không bộ nào tốt hơn FS0**. FS1 gần như không đổi gì: mã −1 đã nằm trong khoảng đầu tiên của các biến `kw_*`, nên cờ mới chủ yếu lặp lại thông tin có sẵn. FS2 làm ROC-AUC giảm 0,003–0,007 ở cả 5 fold. Kết quả này trái với kỳ vọng ban đầu là bỏ biến trùng sẽ có lợi. Khi đo Log Loss sau hiệu chỉnh, FS2 cũng kém FS0 0,004 ở cả 5 fold.

M3 thì ngược lại: FS2 nâng Macro-F1 thêm 0,017 ở cả 5 fold, nhưng ROC-AUC chỉ tăng 0,001. Phần lớn lợi ích vì vậy đến từ việc xác suất bớt lệch về một phía, chứ không phải từ khả năng xếp hạng tốt hơn. Dù vậy M3 trên FS2 vẫn kém M6.

## 3. Loại 12 biến `kw_*` và `self_reference_*` (A2)

**Bảng 3. Kết quả khi bỏ 12 biến, trung bình 5 fold**

| Mô hình | Macro-F1 đủ biến | Macro-F1 bỏ 12 biến | Thay đổi | AUC đủ biến | AUC bỏ 12 biến | Log Loss đủ biến | Log Loss bỏ 12 biến |
|---|---:|---:|---:|---:|---:|---:|---:|
| M1 | 0,494 | 0,591 | +0,097 | 0,627 | 0,660 | 1,520 | 1,556 |
| M3 | 0,618 | 0,591 | −0,028 | 0,682 | 0,663 | 1,368 | 1,348 |
| M6, 3 khoảng | 0,641 | 0,610 | −0,030 | 0,690 | 0,657 | 0,821 | 0,740 |
| M6, 10 khoảng | 0,647 | 0,614 | −0,033 | 0,702 | 0,661 | 0,885 | 0,782 |
| M7 | 0,618 | 0,571 | −0,047 | 0,680 | 0,642 | 0,642 | 0,662 |
| M10 | 0,641 | 0,610 | −0,030 | 0,690 | 0,657 | 0,635 | 0,653 |
| M6, 10 khoảng + Temperature | 0,647 | 0,614 | −0,033 | 0,702 | 0,661 | 0,627 | 0,650 |
| M11 | 0,647 | 0,620 | −0,027 | 0,696 | 0,662 | 0,889 | 0,790 |
| M12 | 0,654 | 0,633 | −0,021 | 0,710 | 0,682 | 0,622 | 0,639 |

**Mô hình phụ thuộc đáng kể nhưng không hoàn toàn vào 12 biến này.** Mô hình được chọn mất 0,033 Macro-F1 và 0,040 ROC-AUC, lớn hơn mọi mức cải thiện đạt được nhờ tối ưu tham số hay ngưỡng. Nếu lấy M0b (Macro-F1 0,348; AUC 0,5) làm mốc, phần AUC vượt trên mức ngẫu nhiên giảm khoảng một phần năm. Tách riêng từng nhóm, bỏ 9 biến `kw_*` làm Macro-F1 giảm 0,013 và bỏ 3 biến `self_reference_*` làm giảm 0,011; bỏ cả hai giảm nhiều hơn tổng hai mức, vì hai nhóm thay thế được một phần cho nhau. Chỉ dùng 12 biến này, M6 vẫn đạt Macro-F1 0,625.

M1 là trường hợp ngược lại: bỏ 12 biến làm Macro-F1 **tăng** 0,097. Các biến này có thang rất lớn, chi phối phương sai làm trơn và mật độ chuẩn khi chưa chuẩn hóa. Đây là lỗi về thang đo của M1, không phải bằng chứng rằng 12 biến vô ích.

**Thứ hạng.** Trong sáu mô hình của bảng độ bền (M1, M3, M6, M7, M10, M12), M12 vẫn đứng đầu, rồi đến M6 và M10; thay đổi duy nhất là M7 tụt xuống dưới M1. Nếu tính cả M11 và bản 10 khoảng, M11 vượt lên trên M6 10 khoảng khi bỏ 12 biến.

**Ý nghĩa.** Phần dữ liệu cho thấy `kw_max_max` bằng đúng `shares` lớn nhất của các bài đăng trước ở cả 723 ngày so sánh được. Quan sát này phù hợp với khả năng các biến `kw_*` chứa lượt chia sẻ phát sinh sau khi bài được đăng. Nhóm chưa đọc được toàn văn bài báo gốc [1] nên chưa có câu trả lời của tác giả về thời điểm tính. Vì vậy có hai cách đọc kết quả:

- Nếu 12 biến có sẵn trước khi đăng, chất lượng dự báo trước xuất bản tương ứng với cột "đủ biến".
- Nếu không, ước lượng thận trọng là cột "bỏ 12 biến": Macro-F1 0,614 và ROC-AUC 0,661 với mô hình được chọn.

Báo cáo không khẳng định mô hình dự báo được trước xuất bản khi còn dùng 12 biến này.

Nguồn số liệu: `results/bo_tro/`, sinh bằng `src/run_ablation.py`.
