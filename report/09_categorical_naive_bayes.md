# Categorical Naive Bayes

## 1. Quy tắc chọn nhánh Categorical tốt nhất

Quy tắc này được viết trước khi chạy tám cấu hình, theo mục 5.1 của đề cương, và áp dụng trên kết quả kiểm định chéo 5 fold của tập huấn luyện:

1. Tìm cấu hình có trung bình Macro-F1 cao nhất. Gọi s là độ lệch chuẩn giữa 5 fold (chia cho 4) của chính cấu hình đó.
2. Ứng viên là các cấu hình có trung bình Macro-F1 thấp hơn mức cao nhất dưới s.
3. Trong các ứng viên, chọn cấu hình có trung bình Log Loss thấp nhất.

Quy tắc không phải là hoàn toàn mù. Giai đoạn thăm dò đã chạy hai trong tám cấu hình (10 khoảng, cả hai cách chia) trên cùng tập huấn luyện và cùng 5 fold, nên kết quả của hai cấu hình này đã được biết trước. Sáu cấu hình 3, 5 và 7 khoảng chưa được chạy khi thăm dò.

## 2. Mô hình

Categorical Naive Bayes ước lượng xác suất của từng khoảng bằng tần suất có làm trơn:

$$P(x_i=v\mid c)=\frac{N_{icv}+\alpha}{N_c+\alpha K_i}$$

N_icv là số bài của lớp c có đặc trưng i rơi vào khoảng v, N_c là số bài của lớp c, K_i là số khoảng thực tế và α = 1. Biến nhị phân có K_i = 2. Với công thức này, xác suất của K_i khoảng luôn cộng lại bằng 1. Cài đặt được đối chiếu với `CategoricalNB` của scikit-learn trên fold thứ nhất ở cấu hình 10 khoảng của cả hai cách chia; xác suất lệch dưới 10⁻¹⁰.

## 3. Kết quả tám cấu hình

M5 dùng equal-width, M6 dùng equal-frequency.

**Bảng 1. Kiểm định chéo 5 fold trên tập huấn luyện (trung bình; ± độ lệch chuẩn giữa fold)**

| Cấu hình | Số khoảng | Macro-F1 | ROC-AUC | Log Loss | Brier | ECE |
|---|---:|---:|---:|---:|---:|---:|
| M0b | – | 0,348 | 0,500 | 0,691 | 0,249 | 0,000 |
| M5 | 3 | 0,623 ± 0,003 | 0,670 | 0,701 | 0,243 | 0,112 |
| M5 | 5 | 0,625 ± 0,005 | 0,675 | 0,726 | 0,247 | 0,133 |
| M5 | 7 | 0,625 ± 0,004 | 0,674 | 0,742 | 0,250 | 0,142 |
| M5 | 10 | 0,632 ± 0,005 | 0,678 | 0,767 | 0,253 | 0,152 |
| M6 | 3 | 0,641 ± 0,007 | 0,690 | 0,821 | 0,259 | 0,178 |
| M6 | 5 | 0,643 ± 0,007 | 0,696 | 0,861 | 0,261 | 0,189 |
| M6 | 7 | 0,645 ± 0,005 | 0,696 | 0,877 | 0,263 | 0,191 |
| M6 | 10 | 0,647 ± 0,007 | 0,702 | 0,885 | 0,262 | 0,194 |

Phân loại và chất lượng xác suất thay đổi ngược chiều nhau:

- **Equal-frequency so với equal-width.** Với cùng số khoảng, M6 cao hơn M5 từ 0,015 đến 0,020 về Macro-F1 và từ 0,020 đến 0,023 về ROC-AUC, ở cả 5 fold. Log Loss, Brier và ECE của M6 lại xấu hơn, cũng ở cả 5 fold.
- **Số khoảng.** Từ 3 lên 10 khoảng, Macro-F1 của M6 tăng 0,006 còn Log Loss xấu đi 0,063. Tăng số khoảng cho mỗi biến nhiều thông tin hơn, nhưng các biến phụ thuộc nhau cũng đóng góp nhiều bằng chứng lặp hơn. Tỷ lệ bài được gán xác suất trên 0,99 tăng từ 6,0% lên 13,3%.

Cả tám cấu hình đều có Log Loss kém M0b. Cấu hình gần nhất là M5 với 3 khoảng (0,701 so với 0,691); Brier của M5 với 3 và 5 khoảng tốt hơn M0b.

So với nhánh Gaussian, mọi cấu hình của cả hai cách chia đều có Macro-F1 cao hơn M3 (0,618) và Log Loss thấp hơn M3 (1,368). Mỗi biến rời rạc đóng góp một lượng có chặn vào điểm log, nên log-odds lớn nhất của M6 với 10 khoảng là 9,9, trong khi của M3 là 47,8.

## 4. Áp dụng quy tắc chọn

M6 với 10 khoảng có Macro-F1 cao nhất (0,6467) và s = 0,0065. Bốn cấu hình M6 đều kém không quá s nên là ứng viên; bốn cấu hình M5 bị loại. Trong các ứng viên, **M6 với 3 khoảng** có Log Loss thấp nhất (0,821) và được chọn.

Hai điểm cần lưu ý khi dùng kết quả này:

- Lựa chọn nằm sát ranh giới: M6 với 3 khoảng kém mức cao nhất 0,0062, chỉ nhỏ hơn s một chút. So theo cặp, M6 với 10 khoảng có Macro-F1 cao hơn ở cả 5 fold. Nếu độ lệch chuẩn chia cho 5 thay vì 4 thì s = 0,0058, M6 với 3 khoảng bị loại và quy tắc chọn M6 với 5 khoảng. Quy tắc đã đặt trước được giữ nguyên, và M6 với 10 khoảng vẫn được chạy làm đối chứng ở các bước sau.
- Ở α = 1, Log Loss phạt chủ yếu sự tự tin quá mức, là phần mà tối ưu α và hiệu chỉnh xác suất sẽ xử lý sau. Thứ hạng Log Loss trước khi hiệu chỉnh vì vậy có thể khác thứ hạng sau khi hiệu chỉnh.

## 5. Vì sao phải dùng K_i thực tế

Thí nghiệm sau khai dư hai khoảng rỗng cho mỗi biến số, với M6 và 10 khoảng.

**Bảng 2. K_i đúng và K_i khai dư**

| α | K_i | Macro-F1 | ROC-AUC | Log Loss | ECE | Tỷ lệ dự đoán Popular |
|---|---|---:|---:|---:|---:|---:|
| 1 | Đúng | 0,647 | 0,702 | 0,885 | 0,194 | 54,9% |
| 1 | Khai dư 2 | 0,647 | 0,702 | 0,885 | 0,194 | 54,9% |
| 10^3,5 | Đúng | 0,639 | 0,698 | 0,632 | 0,030 | 61,0% |
| 10^3,5 | Khai dư 2 | 0,611 | 0,698 | 0,648 | 0,084 | 72,3% |

Với α = 1, ảnh hưởng không đáng kể vì N_c vào khoảng 11.800–13.500 trong phần học, lớn hơn nhiều so với αK_i. Với α lớn, khai dư làm mẫu số của lớp ít bài tăng tương đối nhiều hơn, nên mọi bài trong một fold được cộng cùng một lượng vào log-odds theo hướng Popular. Vì lượng này giống nhau giữa các bài, thứ hạng và ROC-AUC không đổi, nhưng nhiều bài vượt ngưỡng 0,5 hơn và Macro-F1 giảm 0,028.

Nguồn số liệu: `results/categorical/`, sinh bằng `src/run_categorical.py`.
