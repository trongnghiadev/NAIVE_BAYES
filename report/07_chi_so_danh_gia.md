# Chỉ số đánh giá và mô hình tham chiếu

## 1. Cách đánh giá

Mọi mô hình được đánh giá bằng kiểm định chéo phân tầng 5 fold trên 31.714 bài của tập huấn luyện, với cùng các fold đã khóa. Trong mỗi fold, tiền xử lý và mô hình chỉ học từ bốn phần còn lại. Mỗi bài được dự đoán đúng một lần, bởi mô hình không thấy bài đó khi học. Tập kiểm thử chưa được dùng.

Mỗi chỉ số được tính riêng trên từng fold rồi lấy trung bình. Hai đại lượng sau được phân biệt:

- **Độ lệch chuẩn giữa các fold** (chia cho 4) đo mức dao động của chỉ số khi đổi fold.
- **Sai số chuẩn** bằng độ lệch chuẩn chia căn bậc hai của 5, đo độ bất định của giá trị trung bình. Đây chỉ là xấp xỉ và thường quá nhỏ, vì phần học của các fold chồng lên nhau.

Báo cáo ghi độ lệch chuẩn sau dấu ±. Các so sánh trong phần này chỉ mang tính mô tả; kiểm định thống kê được làm ở bước đánh giá cuối.

## 2. Các chỉ số

Lớp dương là Popular. Một bài được dự đoán là Popular khi xác suất từ 0,5 trở lên.

| Chỉ số | Ý nghĩa | Quy ước |
|---|---|---|
| Accuracy | Tỷ lệ dự đoán đúng | |
| Precision, Recall | Độ chính xác và độ bao phủ của lớp Popular | Bằng 0 khi mẫu số bằng 0 |
| Macro-F1 | Trung bình F1 của hai lớp; tiêu chí phân loại chính | F1 bằng 0 khi mẫu số bằng 0 |
| ROC-AUC | Xác suất một bài Popular có điểm cao hơn một bài Unpopular | Hai điểm bằng nhau tính 1/2 |
| Log Loss | Trung bình −ln P(lớp đúng) | Xem bên dưới |
| Brier | Trung bình bình phương sai lệch giữa xác suất và nhãn | |
| ECE | Sai lệch giữa xác suất dự đoán và tỷ lệ thực tế | 10 khoảng đều [j/10; (j+1)/10), khoảng cuối chứa cả 1 |

Log Loss được tính trực tiếp từ log của xác suất hậu nghiệm. Cách làm thông thường là tính xác suất trước, chặn vào khoảng [ε; 1 − ε] với ε = 2,2×10⁻¹⁶ rồi mới lấy log. Cách này giới hạn mức phạt của một dự đoán sai ở −ln ε ≈ 36,04, dù mô hình tự tin đến đâu. Vì bản thăm dò và nhiều thư viện dùng cách có chặn, báo cáo ghi cả hai số khi chúng khác nhau.

Các hàm chỉ số được viết lại và kiểm tra bằng một ví dụ 6 mẫu tính tay. Trên dữ liệu ngẫu nhiên, Accuracy, Precision, Recall, Macro-F1, ROC-AUC, Log Loss và Brier khớp scikit-learn với sai lệch dưới 10⁻¹².

## 3. Hai mô hình tham chiếu

M0 luôn dự đoán lớp đông nhất của phần học và chỉ được chấm trên nhãn. M0b gán cho mọi bài cùng một xác suất, bằng tỷ lệ Popular của phần học.

**Bảng 1. Kết quả hai mô hình tham chiếu (trung bình 5 fold)**

| Mã | Accuracy | Precision | Recall | Macro-F1 | ROC-AUC | Log Loss | Brier | ECE |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| M0 | 0,534 | 0,534 | 1,000 | 0,348 | – | – | – | – |
| M0b | 0,534 | 0,534 | 1,000 | 0,348 | 0,500 | 0,691 | 0,249 | 0,000 |

Độ lệch chuẩn giữa các fold của hai mô hình không quá 0,0001, vì các fold được chia phân tầng theo nhãn.

Accuracy 0,534 trông như có khả năng dự đoán, nhưng Macro-F1 chỉ đạt 0,348 vì F1 của lớp Unpopular bằng 0.

M0b là mốc quan trọng của Log Loss. Với tỷ lệ Popular p ≈ 0,534, Log Loss của M0b bằng entropy của nhãn: −p ln p − (1 − p) ln(1 − p) ≈ 0,691. Đây là mức thấp nhất đạt được khi không dùng đặc trưng nào. Một mô hình có Log Loss cao hơn 0,691 cho xác suất tệ hơn việc bỏ qua toàn bộ đặc trưng, dù nhãn dự đoán của nó có thể vẫn tốt. ECE của M0b gần bằng 0 cũng cho thấy ECE thấp chưa đủ để kết luận mô hình tốt: M0b không phân biệt được bài nào với bài nào.

Nguồn số liệu: `results/m0/`, sinh bằng `src/evaluation.py`.
