# Hiệu chỉnh xác suất

## 1. Phương pháp

Naive Bayes với tham số mặc định xếp hạng bài viết khá tốt nhưng xác suất quá tự tin. Hiệu chỉnh giữ nguyên mô hình và chỉ biến đổi log-odds z = s₁ − s₀.

**Temperature Scaling (M10)** dùng một tham số T > 0:

$$p_T=\operatorname{sigmoid}(z/T),\qquad J(T)=\frac1n\sum_k\left[\log(1+e^{z_k/T})-y_kz_k/T\right]$$

T > 1 nghĩa là mô hình gốc quá tự tin. Phép chia cho T dương không đổi thứ tự và không đổi dấu của z, nên ROC-AUC và nhãn ở ngưỡng 0,5 giữ nguyên. Số hạng log(1 + eᵘ) được tính bằng `logaddexp` để không tràn số.

J là hàm lồi theo b = 1/T, vì mỗi số hạng log(1 + e^{bz}) − ybz lồi theo b. Đổi biến b = 10⁻ᵗ là phép biến đổi đơn điệu nên J theo t = log₁₀ T vẫn chỉ có một đáy. Vì vậy ở đây Brent được dùng trực tiếp trên miền [−2; 3] mà không cần khảo sát lưới.

**Platt scaling (M10b)** dùng hai tham số, p = sigmoid(Az + B). A và B được tìm bằng phương pháp Newton trên cùng hàm Log Loss. Tham số B dời ngưỡng quyết định, nên nhãn có thể thay đổi.

**Tránh rò rỉ dữ liệu.** Trong mỗi fold ngoài, phần học được chia tiếp thành 5 fold trong. Mỗi bài của phần học nhận z từ một mô hình không thấy bài đó, rồi T hoặc (A, B) được ước lượng trên các z này. Mô hình nền sau đó được học lại trên toàn phần học. Khi cần α tối ưu, α cũng được chọn trên các fold trong. Fold kiểm định ngoài chỉ dùng để chấm, nên so sánh dưới đây không có thiên lệch chọn tham số như M4 và M7 ở phần trước.

## 2. Kết quả

Hai yếu tố được kết hợp: α mặc định hoặc α tối ưu trong phần học, và cách hiệu chỉnh. Isotonic regression sẽ được bổ sung ở phần thí nghiệm mở rộng.

**Bảng 1. Nhánh Categorical được chọn (equal-frequency, 3 khoảng), trung bình 5 fold ngoài**

| α | Hiệu chỉnh | Log Loss | Brier | ECE | Macro-F1 | ROC-AUC |
|---|---|---:|---:|---:|---:|---:|
| 1 (M6) | Không | 0,821 | 0,259 | 0,178 | 0,641 | 0,690 |
| 1 (**M10**) | Temperature | 0,635 | 0,222 | 0,022 | 0,641 | 0,690 |
| 1 (**M10b**) | Platt | 0,634 | 0,222 | 0,013 | 0,638 | 0,690 |
| Tối ưu | Không | 0,643 | 0,226 | 0,034 | 0,623 | 0,680 |
| Tối ưu | Temperature | 0,641 | 0,225 | 0,026 | 0,623 | 0,680 |
| Tối ưu | Platt | 0,641 | 0,225 | 0,021 | 0,632 | 0,680 |

**Bảng 2. Đối chứng equal-frequency, 10 khoảng**

| α | Hiệu chỉnh | Log Loss | Brier | ECE | Macro-F1 | ROC-AUC |
|---|---|---:|---:|---:|---:|---:|
| 1 (M6) | Không | 0,885 | 0,262 | 0,194 | 0,647 | 0,702 |
| 1 | Temperature | 0,627 | 0,219 | 0,021 | 0,647 | 0,702 |
| 1 | Platt | 0,626 | 0,218 | 0,011 | 0,643 | 0,702 |
| Tối ưu | Không | 0,632 | 0,221 | 0,032 | 0,639 | 0,698 |
| Tối ưu | Temperature | 0,630 | 0,220 | 0,020 | 0,639 | 0,698 |
| Tối ưu | Platt | 0,630 | 0,220 | 0,022 | 0,643 | 0,698 |

T của M10 nằm trong khoảng 3,36–3,40 trên 5 fold; bản 10 khoảng có T từ 3,81 đến 3,87. Brent cần 14 lần gọi hàm ở mỗi fold cho cả hai bản này, và 13 lần cho M3 cùng các cấu hình có α tối ưu. Ở mọi fold, bước tìm α đều dừng tại một cực tiểu trong khoảng, không sát biên.

![Biểu đồ reliability](../results/hieu_chinh/reliability.png)

**Hình 1. Xác suất dự đoán và tỷ lệ Popular thực tế, dự đoán ngoài fold của nhánh 3 khoảng.** Trước hiệu chỉnh, các bài được gán xác suất trên 0,9 chỉ có 75% là Popular, và các bài được gán dưới 0,1 vẫn có 29%. Sau hiệu chỉnh, các điểm nằm gần đường chéo. Khoảng ngoài cùng có rất ít bài nên khoảng tin cậy rộng.

## 3. Nhận xét

**Hiệu chỉnh tốt hơn tối ưu α.** So với α tối ưu, M10 có Log Loss thấp hơn 0,008 và Macro-F1 cao hơn 0,017, đều ở cả 5 fold. Với 10 khoảng, hai mức chênh là 0,005 và 0,007, cũng ở cả 5 fold. M10 còn có Log Loss thấp hơn cả M7 (0,642), dù M7 được ước lượng lạc quan. Tối ưu α giảm sự tự tin bằng cách làm yếu từng phân phối có điều kiện, nên mất một phần thông tin và ROC-AUC giảm 0,010. Temperature chỉ đổi thang của kết quả cuối.

**Kết hợp cả hai không tốt hơn.** Sau khi tối ưu α, T chỉ còn khoảng 1,1 và Log Loss giảm thêm 0,002. Kết quả vẫn kém M10 ở cả 5 fold vì phần thông tin đã mất không lấy lại được.

**Temperature so với Platt.** Platt có Log Loss thấp hơn 0,001 và ECE thấp hơn 0,009 ở cả 5 fold, nhưng Macro-F1 thấp hơn 0,003. Chênh lệch Log Loss này quá nhỏ để có ý nghĩa thực tế. Ưu điểm của Temperature là giữ nguyên nhãn và thứ hạng; ưu điểm của Platt là sửa được độ lệch chung, vì B khác 0. Với M3, độ lệch này lớn: Platt nâng Macro-F1 từ 0,618 lên 0,634, còn Temperature không thay đổi.

**Hiệu chỉnh không cải thiện khả năng phân loại.** Trên 5 cấu hình dùng Temperature, không có nhãn nào bị đổi. M10 vẫn kém Logistic Regression (Log Loss 0,622; Macro-F1 0,654) và Random Forest (0,606; 0,668).

**Lựa chọn 3 khoảng cần xem lại.** Quy tắc đặt trước chọn 3 khoảng vì Log Loss tại α = 1 thấp hơn 10 khoảng (0,821 so với 0,885). Sau hiệu chỉnh, thứ tự này đảo ngược: 10 khoảng có Log Loss thấp hơn 0,008, Macro-F1 cao hơn 0,006 và ROC-AUC cao hơn 0,011, đều ở cả 5 fold. Lợi thế ban đầu của 3 khoảng là ít tự tin hơn, và đó chính là phần mà hiệu chỉnh xử lý được. Lựa chọn theo quy tắc cũ được giữ trong phần này; bước chọn mô hình cuối bằng nested CV cần so các cấu hình sau khi hiệu chỉnh.

**α tối ưu phụ thuộc số bài.** Trong fold trong, phần học chỉ bằng 80% và log₁₀ α tối ưu là 3,89, thấp hơn 3,99 của phần trước. Tỷ số hai giá trị α khoảng 1,24, gần với tỷ số số bài 1/0,8 = 1,25. Điều này phù hợp với công thức làm trơn, trong đó tác động của α được so với số bài của mỗi lớp.

## 4. Hàm mục tiêu thứ tư của so sánh tối ưu

Để so các phương pháp trên cùng định nghĩa với ba hàm mục tiêu trước, J(t) ở đây là Log Loss trung bình 5 fold khi chia log-odds ngoài fold cho T = 10ᵗ. T của M10 không lấy từ bước này.

**Bảng 3. log₁₀ T, miền [−2; 3], dung sai 10⁻³**

| Mô hình nền | Phương pháp | t tìm được | Log Loss | Khoảng chứa nghiệm | Tổng số lần gọi |
|---|---|---:|---:|---:|---:|
| 3 khoảng | Lưới đặc | 0,529 | 0,6349 | 999 | 1.010 |
| | Lưới nhiều tầng | 0,529 | 0,6349 | 45 | 56 |
| | Golden Section | 0,530 | 0,6349 | 17 | 28 |
| | Brent | 0,530 | 0,6349 | 9 | **20** |
| 10 khoảng | Lưới đặc | 0,582 | 0,6274 | 999 | 1.010 |
| | Lưới nhiều tầng | 0,582 | 0,6274 | 45 | 56 |
| | Golden Section | 0,582 | 0,6274 | 17 | 28 |
| | Brent | 0,582 | 0,6274 | 9 | **20** |

![Log Loss theo nhiệt độ](../results/hieu_chinh/o1_nhiet_do_khao_sat.png)

**Hình 2. Log Loss và Macro-F1 theo log₁₀ T.** Hàng trên là toàn miền, trục Log Loss theo thang log; hàng dưới phóng to vùng quanh đáy. Macro-F1 không đổi vì T không đổi nhãn.

Kết quả nhất quán với các hàm mục tiêu trước: bốn cách cho cùng nghiệm và Brent cần ít lần gọi nhất. Lợi ích cũng tùy mốc: so với lưới đặc, Brent giảm khoảng 50 lần và Golden Section 36 lần; so với lưới nhiều tầng, chỉ còn 2,8 lần và 2,0 lần. Riêng lưới thưa bước 0,5 không nên dùng một mình ở đây: với nền 10 khoảng, nó dừng tại t = 0,5 và lệch Log Loss 0,0023, lớn hơn cả chênh lệch giữa Temperature và Platt. Vì J có một đáy, có thể bỏ lưới thưa; khi đó Brent cần 14 lần gọi và Golden Section cần 20. Bảng đầy đủ bốn hàm mục tiêu nằm ở `results/hieu_chinh/o1_day_du.csv`.

## 5. Trả lời RQ4, phần hiệu chỉnh

Trên kiểm định chéo, giả thuyết H4a được ủng hộ: Temperature Scaling giảm Log Loss nhiều hơn tối ưu α và không đổi nhãn ở ngưỡng 0,5. Kết luận cuối cùng cần kết quả trên tập kiểm thử, và các so sánh ở đây chưa qua kiểm định thống kê.

Nguồn số liệu: `results/hieu_chinh/`, sinh bằng `src/run_calibration.py`.
