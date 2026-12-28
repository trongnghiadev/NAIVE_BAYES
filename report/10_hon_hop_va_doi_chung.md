# Naive Bayes hỗn hợp và mô hình đối chứng

## 1. Naive Bayes hỗn hợp (M11)

Hai nhánh trước dùng một kiểu phân phối cho mọi biến. Naive Bayes hỗn hợp dùng phân phối chuẩn cho nhóm biến G và phân phối phân loại cho nhóm biến C:

$$s_c=\log P(c)+\sum_{i\in G}\log N(x_i;\mu_{ic},\hat\sigma_{ic}^2)+\sum_{j\in C}\log P(x_j\mid c)$$

Một biến số thuộc nhóm G khi giá trị phổ biến nhất của nó chiếm dưới 5% số bài trong phần học của fold. Biến có nhiều giá trị lặp, ví dụ nhiều số 0, không thể có dạng chuẩn dù biến đổi thế nào. Các biến còn lại, gồm cả 14 biến nhị phân, thuộc nhóm C. Quy tắc được áp dụng riêng trong từng fold; cả 5 fold đều cho cùng 20 biến Gaussian và 38 biến phân loại.

Nhóm G được biến đổi Yeo-Johnson rồi chuẩn hóa như M3. Nhóm C được chia 10 khoảng equal-frequency như M6. Log của xác suất tiên nghiệm chỉ được cộng một lần. Khi đưa mọi biến vào nhóm G, mô hình cho kết quả trùng M3; khi đưa mọi biến vào nhóm C, kết quả trùng M6.

## 2. Mô hình đối chứng

- **M12, Logistic Regression:** dữ liệu Log1p rồi chuẩn hóa. Mô hình tuyến tính, không giả định các đặc trưng độc lập.
- **M13, Random Forest:** dữ liệu gốc, 300 cây, tối thiểu 5 bài mỗi lá.

Hai mô hình dùng thư viện scikit-learn, tham số cố định từ giai đoạn thăm dò và không được tối ưu thêm.

## 3. So sánh các mô hình cơ sở

**Bảng 1. Kiểm định chéo 5 fold trên tập huấn luyện (trung bình)**

| Mô hình | Macro-F1 | Accuracy | ROC-AUC | Log Loss | Brier | ECE |
|---|---:|---:|---:|---:|---:|---:|
| M0b: xác suất cố định | 0,348 | 0,534 | 0,500 | 0,691 | 0,249 | 0,000 |
| M1: Gaussian, dữ liệu gốc | 0,494 | 0,532 | 0,627 | 1,520 | 0,316 | 0,263 |
| M1b: Gaussian, chuẩn hóa | 0,588 | 0,595 | 0,672 | 2,300 | 0,341 | 0,323 |
| M2: Gaussian, Log1p | 0,621 | 0,621 | 0,673 | 1,606 | 0,302 | 0,257 |
| M3: Gaussian, Yeo-Johnson | 0,618 | 0,620 | 0,682 | 1,368 | 0,304 | 0,267 |
| M5: Categorical, equal-width, 10 khoảng | 0,632 | 0,635 | 0,678 | 0,767 | 0,253 | 0,152 |
| M6: Categorical, equal-frequency, 3 khoảng | 0,641 | 0,642 | 0,690 | 0,821 | 0,259 | 0,178 |
| M6: Categorical, equal-frequency, 10 khoảng | 0,647 | 0,649 | 0,702 | 0,885 | 0,262 | 0,194 |
| M11: hỗn hợp | 0,647 | 0,648 | 0,696 | 0,889 | 0,260 | 0,186 |
| M12: Logistic Regression | 0,654 | 0,657 | 0,710 | 0,622 | 0,216 | 0,013 |
| M13: Random Forest | 0,668 | 0,672 | 0,733 | 0,606 | 0,209 | 0,029 |

Log Loss trong bảng được tính trong miền log, không chặn. Bản có chặn chỉ khác ở M1 (1,023), M1b (1,801) và M2 (1,486).

**Ba nhánh Naive Bayes.** M6 và M11 tốt hơn nhánh Gaussian M3 ở mọi chỉ số trong bảng; M5 tốt hơn M3 ở mọi chỉ số trừ ROC-AUC (0,678 so với 0,682). M11 chưa cho thấy lợi ích so với M6 với 10 khoảng: Macro-F1 bằng nhau đến ba chữ số thập phân (M11 cao hơn ở 2 trên 5 fold), ROC-AUC thấp hơn 0,006 ở cả 5 fold, còn ECE thấp hơn 0,008 ở cả 5 fold. Log Loss của M11 lại cao hơn 0,004 về trung bình. Việc tách nhóm biến giảm ECE và Brier nhưng không cải thiện Log Loss và không giúp phân loại tốt hơn.

**So với đối chứng.** Mọi cấu hình Naive Bayes trong Bảng 1 đều kém cả hai mô hình đối chứng ở mọi chỉ số. Với M6 (10 khoảng) và M11, điều này đúng trên từng fold trong cả 5 fold.

**Bảng 2. Khoảng cách từ M6 (10 khoảng) đến hai đối chứng, trung bình hiệu theo từng fold**

| Đối chứng | Macro-F1 | ROC-AUC | Log Loss | Brier | ECE |
|---|---:|---:|---:|---:|---:|
| M12 trừ M6 | +0,007 | +0,009 | −0,263 | −0,046 | −0,181 |
| M13 trừ M6 | +0,021 | +0,032 | −0,279 | −0,052 | −0,165 |

M6 với 10 khoảng là cấu hình Naive Bayes có Macro-F1 cao nhất tính đến bước này. Mô hình này kém Random Forest 0,021 về Macro-F1, 0,023 về Accuracy và 0,032 về ROC-AUC. Khoảng cách về phân loại nhỏ hơn nhiều so với khoảng cách về chất lượng xác suất: Log Loss của M6 là 0,885, còn của Random Forest là 0,606. Điều này phù hợp với đặc điểm đã biết của Naive Bayes: giả định độc lập sai làm xác suất lệch mạnh nhưng ảnh hưởng ít hơn đến thứ hạng và nhãn dự đoán.

Mốc accuracy 67% và AUC 0,73 trong tài liệu của bộ dữ liệu không được so trực tiếp, vì dùng giao thức cửa sổ trượt theo thời gian.

Về chi phí, một lần huấn luyện trên phần học của một fold mất khoảng 0,1 giây với M6, 0,5 giây với M11, 2,2 giây với M12 và 4,9 giây với M13 (gồm cả tiền xử lý). Các số này đo một lần trong container Docker có 8 CPU, chỉ để tham khảo; M13 dùng mọi CPU, còn phần Naive Bayes tự viết chạy tuần tự.

## 4. Tối ưu luân phiên α và `var_smoothing` cho M11 (sơ bộ)

M11 có hai tham số làm trơn. Hàm mục tiêu J là Log Loss trung bình 5 fold, tính theo a = log₁₀ α và v = log₁₀ `var_smoothing`. Mỗi vòng cố định một tham số và tối ưu tham số kia: quét lưới bước 0,5 trên toàn miền, rồi dùng Brent có chặn của SciPy quanh điểm lưới tốt nhất. Quá trình dừng khi một vòng giảm J dưới 10⁻⁴ hoặc sau 5 vòng.

**Bảng 3. Quá trình tối ưu**

| Vòng | a | v | Log Loss |
|---:|---:|---:|---:|
| 0 (mặc định) | 0 | −9 | 0,8887 |
| 1 | 4,326 | 0,274 | 0,6501 |
| 2 | 3,512 | 0,614 | 0,6282 |
| 3 | 3,407 | 0,725 | 0,6271 |
| 4 | 3,381 | 0,759 | 0,6271 |

Nghiệm nằm trong miền, không ở biên. Lưới hai chiều đủ 589 điểm có giá trị thấp nhất 0,6284 tại a = 3,5 và v = 0,5, gần nghiệm luân phiên và cao hơn một chút. Tối ưu từng tọa độ không bảo đảm cực tiểu toàn cục, nhưng lưới không cho thấy vùng nào tốt hơn.

**Bảng 4. M11 trước và sau tối ưu**

| | Macro-F1 | ROC-AUC | Log Loss | Brier | ECE |
|---|---:|---:|---:|---:|---:|
| M11 mặc định | 0,647 | 0,696 | 0,889 | 0,260 | 0,186 |
| M11 đã tối ưu | 0,644 | 0,701 | 0,627 | 0,219 | 0,011 |

Sau tối ưu, Log Loss thấp hơn M0b (0,691), Brier và ECE cũng giảm mạnh. Macro-F1 giảm nhẹ 0,002 (chỉ tăng ở 1 trên 5 fold). Mô hình vẫn kém Random Forest 0,021 về Log Loss và 0,023 về Macro-F1.

Đây là kết quả sơ bộ và lạc quan, vì tham số được chọn trên chính 5 fold dùng để báo cáo. Kết quả này không được so ngang hàng với các mô hình trong Bảng 1. Đánh giá không thiên lệch cần kiểm định chéo lồng nhau và tập kiểm thử.

Nguồn số liệu: `results/doi_chung/`, sinh bằng `src/run_mixed_controls.py`.
