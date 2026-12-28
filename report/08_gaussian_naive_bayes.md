# Gaussian Naive Bayes

## 1. Mô hình

Gaussian Naive Bayes giả định mỗi đặc trưng có phân phối chuẩn trong từng lớp và các đặc trưng độc lập với nhau khi biết lớp. Điểm log của lớp c là:

$$s_c=\log P(c)-\frac12\sum_i\left[\log(2\pi\hat\sigma_{ic}^2)+\frac{(x_i-\mu_{ic})^2}{\hat\sigma_{ic}^2}\right],\qquad \hat\sigma_{ic}^2=\sigma_{ic}^2+\varepsilon$$

Xác suất hậu nghiệm được tính bằng cách trừ điểm lớn nhất trước khi lấy hàm mũ, nên không bị underflow. Lượng làm trơn ε bằng `var_smoothing` (10⁻⁹) nhân phương sai lớn nhất của các đặc trưng, giống scikit-learn.

Bốn cấu hình chỉ khác nhau ở tiền xử lý của 44 biến số; 14 biến nhị phân luôn giữ nguyên.

| Mã | Tiền xử lý biến số |
|---|---|
| M1 | Không |
| M1b | Chuẩn hóa |
| M2 | Log1p cho 14 biến, rồi chuẩn hóa |
| M3 | Yeo-Johnson, rồi chuẩn hóa |

Trên cả 5 fold và cả 4 cấu hình, xác suất tự tính lệch so với `GaussianNB` của scikit-learn không quá 1,0×10⁻¹³.

## 2. Kết quả

**Bảng 1. Kiểm định chéo 5 fold trên tập huấn luyện (trung bình; ± độ lệch chuẩn giữa fold)**

| Mã | Macro-F1 | ROC-AUC | Log Loss | Log Loss có chặn | Brier | ECE |
|---|---:|---:|---:|---:|---:|---:|
| M0b | 0,348 | 0,500 | 0,691 | 0,691 | 0,249 | 0,000 |
| M1 | 0,494 ± 0,020 | 0,627 | 1,520 ± 0,390 | 1,023 | 0,316 | 0,263 |
| M1b | 0,588 ± 0,011 | 0,672 | 2,300 ± 0,395 | 1,801 | 0,341 | 0,323 |
| M2 | 0,621 ± 0,008 | 0,673 | 1,606 ± 0,131 | 1,486 | 0,302 | 0,257 |
| M3 | 0,618 ± 0,005 | 0,682 | 1,368 ± 0,050 | 1,368 | 0,304 | 0,267 |

Cả bốn cấu hình đều có Log Loss và Brier kém hơn M0b, dù Macro-F1 và ROC-AUC cao hơn. Mô hình xếp hạng bài viết có ích, nhưng xác suất của nó không dùng trực tiếp được.

## 3. Tách tác động của chuẩn hóa và của phép biến đổi

M2 và M3 đều kèm chuẩn hóa, nên phải so với M1b chứ không so với M1.

**Bảng 2. Thay đổi chỉ số, tính theo từng fold rồi lấy trung bình**

| So sánh | Macro-F1 | ROC-AUC | Log Loss | Log Loss có chặn | Brier | ECE |
|---|---:|---:|---:|---:|---:|---:|
| Chuẩn hóa: M1 → M1b | +0,094 | +0,045 | +0,780 | +0,778 | +0,026 | +0,060 |
| Log1p: M1b → M2 | +0,033 | +0,001 | −0,695 | −0,315 | −0,040 | −0,067 |
| Yeo-Johnson: M1b → M3 | +0,031 | +0,011 | −0,932 | −0,433 | −0,037 | −0,057 |

Trừ thay đổi ROC-AUC của Log1p (tăng ở 3 trên 5 fold), mọi thay đổi trong bảng cùng dấu ở cả 5 fold.

**Chuẩn hóa cải thiện phân loại nhưng làm xác suất xấu đi.** Trên dữ liệu gốc, phương sai lớn nhất thuộc `kw_max_max`, nên ε khoảng 46, lớn hơn phương sai của 43 trên 58 biến. Các biến có phương sai nhỏ bị làm phẳng: trên fold thứ nhất, 36 biến đóng góp trung bình dưới 0,001 vào log-odds, trong đó có 12 trên 14 biến nhị phân. M1 vì vậy bỏ qua phần lớn đặc trưng và chỉ nhận ra 24,6% số bài Popular. Sau chuẩn hóa, mọi biến đều có tác dụng, nên khả năng phân loại tăng. Đồng thời, mô hình tự tin quá mức: trung vị của |log-odds| tăng từ 1,56 lên 4,21. Một giải thích phù hợp là nhiều biến phụ thuộc nhau cùng được cộng vào điểm log nên bằng chứng bị đếm lặp; phần này chưa được tách riêng khỏi tác động của các giá trị rất xa trung bình.

**Phép biến đổi cải thiện cả hai mặt so với M1b.** Biến lệch mạnh có các giá trị rất xa trung bình, và mật độ chuẩn phạt chúng theo bình phương khoảng cách. Trên fold thứ nhất, riêng `self_reference_min_shares` có lúc đóng góp tới 365 vào log-odds của M1b. Sau Yeo-Johnson, mức đóng góp lớn nhất của một biến bất kỳ là 23,6.

Trong mức tăng Macro-F1 từ M1 đến M3 (0,125), chuẩn hóa chiếm 0,094 và Yeo-Johnson chiếm 0,031. Phần lớn cải thiện đến từ chuẩn hóa.

**M2 và M3 gần ngang nhau về phân loại.** M3 kém M2 0,003 về Macro-F1, nhỏ hơn độ lệch chuẩn giữa các fold, nhưng cao hơn 0,010 về ROC-AUC ở cả 5 fold và có Log Loss thấp hơn. Brier và ECE của M3 lại kém M2 một chút. M3 vẫn rất tự tin: 34,1% số bài được gán xác suất trên 0,99 cho lớp dự đoán, nhưng chỉ 72,7% trong số đó đúng.

## 4. Ảnh hưởng của việc chặn xác suất

Với M1, M1b và M2, hai cách tính Log Loss khác nhau rõ. Một số ít bài bị dự đoán sai với log-odds rất lớn (có bài vượt 2.700) chiếm phần đáng kể của Log Loss không chặn, và độ lệch chuẩn giữa các fold cũng lớn theo. Cách có chặn che đi hiện tượng này.

Hệ quả là thứ hạng của M1 và M3 phụ thuộc cách tính: khi không chặn, Log Loss trung bình của M3 thấp hơn (1,368 so với 1,520); khi có chặn, M1 thấp hơn (1,023 so với 1,368) ở cả 5 fold. Ngay cả khi không chặn, M1 vẫn thấp hơn ở 3 trên 5 fold. Trung bình bị đảo bởi hai bài đoán sai có mất mát trên 2.400; bỏ hai bài này, Log Loss của M1 còn khoảng 1,356. Vì vậy chưa có cơ sở để nói M3 cải thiện Log Loss so với M1.

Log Loss có chặn còn nhạy với sai số làm tròn. Tính từ xác suất của scikit-learn, M1 cho 1,0236 thay vì 1,0233, dù hai bộ xác suất chỉ lệch nhau 10⁻¹³. Khi xác suất rất gần 1, sai số ở chữ số cuối có thể đưa nó thành đúng 1, và mức phạt của một dự đoán sai nhảy lên 36,04. Tính trong miền log tránh được vấn đề này.

## 5. Làm trơn riêng từng biến tương đương với chuẩn hóa

Một cách sửa khác là làm trơn theo thang đo của từng biến: σ̂²_ic = σ²_ic + s·Var(X_i). Cách này không cần chạy như một mô hình mới.

Đặt z_i = (x_i − m_i)/d_i với d_i² = Var(X_i). Khi đó trung bình của z_i trong lớp c là (μ_ic − m_i)/d_i, phương sai trong lớp là σ²_ic/d_i², và phương sai chung của mọi z_i bằng 1. Làm trơn chung trên z với `var_smoothing` = s cộng đúng s vào mọi phương sai, nên:

$$\frac{(z_i-\mu^z_{ic})^2}{\sigma_{ic}^2/d_i^2+s}=\frac{(x_i-\mu_{ic})^2}{\sigma_{ic}^2+s\,d_i^2}$$

$$\log\left(\frac{\sigma_{ic}^2}{d_i^2}+s\right)=\log\left(\sigma_{ic}^2+s\,d_i^2\right)-\log d_i^2$$

Số hạng log d_i² giống nhau ở hai lớp nên triệt tiêu khi tính xác suất hậu nghiệm. Hai cách cho cùng kết quả.

Kiểm tra số trên fold thứ nhất, với cả 58 biến được chuẩn hóa và s bằng 10⁻⁹, 10⁻³, 10⁻¹ và 1, cho sai lệch xác suất lớn nhất là 2,9×10⁻¹². Chứng minh cần mọi biến đều được chuẩn hóa và không có biến hằng. M1b và M3 giữ nguyên biến nhị phân, nên với hai cấu hình này sự tương đương chỉ đúng cho 44 biến số.

Nguồn số liệu: `results/gaussian/`, sinh bằng `src/run_gaussian.py`.
