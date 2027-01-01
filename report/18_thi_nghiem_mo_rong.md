# Thí nghiệm mở rộng

Năm thí nghiệm mở rộng đều đã hoàn thành: N4, N3 (tính toán số), M10c, E1 và E2 (mô hình). Không cấu hình nào ở đây thuộc danh sách ứng viên của mô hình cuối, vì danh sách đó đã được cố định trước.

## 1. N4: trường hợp biên của Log-Sum-Exp

**Bảng 1. log(Σeˢ) ở float64 trong các trường hợp biên**

| Điểm log s | Giá trị đúng | Tính trực tiếp | Log-Sum-Exp | Sai lệch của Log-Sum-Exp |
|---|---:|---:|---:|---:|
| 0; 0 | 0,6931 | 0,6931 | 0,6931 | 2×10⁻¹⁷ |
| −1000; −1000 | −999,3069 | −∞ | −999,3069 | 6×10⁻¹⁴ |
| 1000; 1000 | 1000,6931 | +∞ | 1000,6931 | 6×10⁻¹⁴ |
| −1000; −1001; −1002 | −999,5924 | −∞ | −999,5924 | 5×10⁻¹⁴ |
| 0; −1000 | 0 | 0 | 0 | 0 |
| 0; −40 | 4,2×10⁻¹⁸ | 0 | 0 | 4×10⁻¹⁸ |
| −∞; −3 | −3 | −3 | −3 | 0 |
| −∞; −∞ | −∞ | −∞ | −∞ | 0 |
| −7,5 (một lớp) | −7,5 | −7,5 | −7,5 | 0 |
| Một triệu số −20 | −6,1845 | −6,1845 | −6,1845 | 5×10⁻¹⁶ |
| 3×10³⁸; −3×10³⁸ | 3×10³⁸ | +∞ | 3×10³⁸ | 0 |

Ở mọi trường hợp, Log-Sum-Exp cho đúng giá trị trong phạm vi vài đơn vị làm tròn, ở cả float64 và float32. Tính trực tiếp hỏng khi mọi điểm rất âm hoặc có điểm rất dương. Khi mọi điểm bằng −∞, hậu nghiệm là 0/0 nên `log_softmax` báo lỗi thay vì trả về một con số tùy ý.

Trường hợp (0; −40) cho thấy một giới hạn: log(1 + e⁻⁴⁰) bị làm tròn thành 0. Sai lệch tuyệt đối chỉ 4×10⁻¹⁸ nhưng sai lệch tương đối là 100%. Bản của SciPy dùng log1p nên giữ được giá trị này. Trong đề tài, hệ quả là một bài đoán đúng với độ tin cậy rất cao có mất mát bằng 0 thay vì 10⁻¹⁸, không ảnh hưởng đến Log Loss trung bình.

## 2. N3: sai số cộng dồn

Điểm log của Naive Bayes là tổng của 59 số (log tiên nghiệm và 58 log thừa số). Bốn cách cộng được so với tổng chính xác tính bằng mpmath:

- **Tuần tự**: cộng lần lượt; chặn sai số tăng tỷ lệ với n.
- **Cộng cặp**: cộng từng cặp rồi cộng các tổng; chặn sai số tăng theo log₂ n.
- **Kahan**: giữ lại phần bị mất ở mỗi bước làm tròn và bù vào bước sau; chặn sai số hầu như không phụ thuộc n.
- **fsum**: cộng chính xác, chỉ làm tròn một lần ở cuối.

![Sai số cộng dồn](../results/mo_rong/n3_sai_so.png)

**Hình 1. Sai số tương đối trung vị của 20 dãy ngẫu nhiên theo số số hạng.**

**Bảng 2. Sai số tương đối trung vị với n = 100.000**

| Loại dãy | Kiểu số | Tuần tự | Cộng cặp | Kahan | fsum |
|---|---|---:|---:|---:|---:|
| Cùng dấu, trong [−5; 0] | float32 | 4,5×10⁻⁶ | 2,4×10⁻⁸ | 1,7×10⁻⁸ | 1,7×10⁻⁸ |
| | float64 | 3,0×10⁻¹⁵ | 4,0×10⁻¹⁷ | 3,3×10⁻¹⁷ | 3,3×10⁻¹⁷ |
| Khử lớn (+a và −a cỡ 10⁴) | float32 | 2,7×10⁻⁴ | 1,4×10⁻⁵ | 1,9×10⁻⁶ | 3,6×10⁻⁸ |
| | float64 | 5,6×10⁻¹³ | 2,2×10⁻¹⁴ | 4,9×10⁻¹⁵ | 5,0×10⁻¹⁷ |
| 10⁸ đứng đầu, sau là số trong [0; 1] | float32 | 5,0×10⁻⁴ | 7,7×10⁻⁸ | 2,5×10⁻⁸ | 2,5×10⁻⁸ |
| | float64 | 1,1×10⁻¹⁴ | 9,6×10⁻¹⁷ | 3,0×10⁻¹⁷ | 3,0×10⁻¹⁷ |

Với dãy cùng dấu, Kahan đạt độ chính xác tốt nhất có thể ở kiểu số đó. Khi có khử lớn, số điều kiện Σ|x|/|Σx| khoảng 32.000 và Kahan không còn đủ: nó bù sai số làm tròn của phép cộng nhưng vẫn tỷ lệ với số điều kiện, còn fsum thì không. Ở trường hợp thứ ba, cộng tuần tự float32 mất toàn bộ các số nhỏ, vì khoảng cách giữa hai số float32 kề nhau quanh 10⁸ là 8.

**Bảng 3. Điểm log thật của 6.343 bài kiểm định ở fold 1**

| Mô hình | Kiểu số | Cách cộng | Sai số tương đối lớn nhất | Sai lệch P(Popular) lớn nhất | Số nhãn thay đổi |
|---|---|---|---:|---:|---:|
| M3 | float32 | Tuần tự | 4,5×10⁻⁷ | 1,2×10⁻⁵ | 0 |
| | float32 | Kahan | 7,0×10⁻⁸ | 3,1×10⁻⁶ | 0 |
| | float64 | Tuần tự | 8,0×10⁻¹⁶ | 3,1×10⁻¹⁴ | 0 |
| M6, 10 khoảng | float32 | Tuần tự | 4,2×10⁻⁷ | 9,4×10⁻⁶ | 0 |
| | float32 | Kahan | 5,2×10⁻⁸ | 1,9×10⁻⁶ | 0 |
| | float64 | Tuần tự | 9,1×10⁻¹⁶ | 2,4×10⁻¹⁴ | 0 |

**Với 58 đặc trưng, cách cộng không quan trọng.** Kahan giảm sai số lớn nhất của điểm log 6–8 lần ở float32, nhưng không đổi nhãn nào. Cộng tuần tự ở float64 đã đủ chính xác. So với N1, thứ quyết định ổn định số của Naive Bayes là chuyển sang miền log để tránh underflow, không phải thuật toán cộng. Kahan hoặc cộng cặp chỉ đáng dùng khi có hàng chục nghìn đặc trưng và phải tính ở float32.

## 3. M10c: isotonic regression

Isotonic regression tìm hàm không giảm g(z) khớp nhất với nhãn, không giả định dạng sigmoid. Hàm được học bằng thuật toán Pool Adjacent Violators: hễ hai khối kề nhau sai thứ tự thì gộp và lấy tỷ lệ chung. Xác suất được chặn trong [10⁻⁶; 1 − 10⁻⁶], vì khối ngoài cùng có thể có tỷ lệ đúng bằng 0 hoặc 1.

**Bảng 4. Thiết kế 2 × 4 đầy đủ: Log Loss / ECE / Macro-F1, trung bình 5 fold**

| Số khoảng | α | Không hiệu chỉnh | Temperature | Platt | Isotonic |
|---|---|---|---|---|---|
| 3 | 1 | 0,821 / 0,178 / 0,641 | 0,635 / 0,022 / 0,641 | **0,634** / 0,013 / 0,638 | 0,636 / **0,012** / 0,639 |
| 3 | Tối ưu | 0,643 / 0,034 / 0,623 | 0,641 / 0,026 / 0,623 | 0,641 / 0,021 / 0,632 | 0,656 / 0,025 / 0,632 |
| 10 | 1 | 0,885 / 0,194 / 0,647 | 0,627 / 0,021 / 0,647 | **0,626** / **0,011** / 0,643 | 0,628 / 0,012 / 0,645 |
| 10 | Tối ưu | 0,632 / 0,032 / 0,639 | 0,630 / 0,020 / 0,639 | 0,630 / 0,022 / 0,643 | 0,639 / 0,024 / 0,643 |

Isotonic linh hoạt hơn nhưng không tốt hơn. Với α = 1, ECE của nó thấp ngang Platt còn Log Loss cao hơn một chút. Với α tối ưu, Log Loss xấu đi rõ rệt vì một số ít bài: 40 trong 31.714 bài (3 khoảng) và 23 bài (10 khoảng) rơi vào khối ngoài cùng, nhận xác suất 10⁻⁶ cho lớp đúng, và riêng chúng đóng góp 0,017 và 0,010 vào Log Loss. Đây là rủi ro của phương pháp phi tham số: đuôi của hàm được quyết định bởi rất ít bài. Temperature với một tham số không gặp vấn đề này.

Ba cách hiệu chỉnh đều có Log Loss thấp hơn tối ưu α khi cùng dùng α = 1 làm nền, nên nhận xét về H4a ở phần trước vẫn giữ nguyên.

## 4. E1: rời rạc hóa theo entropy (MDLP)

Equal-width và equal-frequency không nhìn nhãn. Phương pháp của Fayyad và Irani chọn điểm cắt làm entropy của nhãn giảm nhiều nhất, rồi lặp lại trên hai nửa. Một điểm cắt chỉ được nhận khi mức giảm entropy vượt chi phí mô tả nó:

$$\text{Gain}>\frac{\log_2(N-1)+\Delta}{N},\qquad \Delta=\log_2(3^k-2)-[kH(S)-k_1H(S_1)-k_2H(S_2)]$$

Vì dùng nhãn, phép này được học lại trong phần học của từng fold, kể cả trong các fold trong khi hiệu chỉnh.

**Bảng 5. MDLP so với equal-frequency, trung bình 5 fold**

| Cấu hình | Log Loss | Macro-F1 | ROC-AUC |
|---|---:|---:|---:|
| M6, 3 khoảng | 0,821 | 0,641 | 0,690 |
| M6, 10 khoảng | 0,885 | 0,647 | 0,702 |
| E1 | 0,902 | 0,648 | 0,704 |
| M6, 10 khoảng + Temperature | 0,627 | 0,647 | 0,702 |
| E1 + Temperature | 0,626 | 0,648 | 0,704 |

MDLP dùng ít khoảng hơn hẳn: tổng 133–144 khoảng cho 44 biến số, trung vị 2–3 khoảng mỗi biến. Có 4–6 biến không có điểm cắt nào được nhận, tức là bị loại khỏi mô hình; bốn trong số đó giống nhau ở cả 5 fold: ba biến `*_negative_polarity` và `abs_title_subjectivity`.

So với 10 khoảng, E1 có Macro-F1 cao hơn 0,002 và ROC-AUC cao hơn 0,002, đều ở 4/5 fold. Mức chênh này nhỏ hơn độ lệch chuẩn của nó giữa các fold, nên chưa thể nói MDLP tốt hơn. Điều rút ra được là MDLP đạt chất lượng tương đương với mô hình gọn hơn và không phải chọn số khoảng.

## 5. E2: PCA rồi Gaussian NB

PCA tạo các thành phần không tương quan, nhằm đưa dữ liệu gần giả định độc lập hơn. Mọi biến được chuẩn hóa trước PCA; số thành phần là số nhỏ nhất đạt 80, 90 hoặc 95% phương sai của phần học.

**Bảng 6. Gaussian NB sau PCA, trung bình 5 fold**

| Tiền xử lý | Cấu hình | Số thành phần | Log Loss | Macro-F1 | ROC-AUC |
|---|---|---:|---:|---:|---:|
| Chuẩn hóa | Không PCA (M1b) | 58 biến | 2,301 | 0,588 | 0,672 |
| | 80% | 22 | 0,858 | 0,575 | 0,658 |
| | 90% | 30 | 0,896 | 0,580 | 0,659 |
| | 95% | 36 | 1,032 | 0,576 | 0,659 |
| Yeo-Johnson | Không PCA (M3) | 58 biến | 1,368 | 0,618 | 0,682 |
| | 80% | 22 | 0,749 | 0,599 | 0,669 |
| | 90% | 29 | 0,754 | 0,600 | 0,672 |
| | 95% | 35 | 0,754 | 0,606 | 0,675 |

PCA giảm Log Loss mạnh vì bớt đếm lặp thông tin, nhưng **Macro-F1 và ROC-AUC giảm ở cả 5 fold trong mọi cấu hình**. Có ba lý do hợp lý:

- PCA không dùng nhãn. Hướng có phương sai nhỏ bị bỏ vẫn có thể giúp phân biệt hai lớp.
- PCA chỉ xóa tương quan trên toàn bộ dữ liệu. Trong từng lớp vẫn còn tương quan, dù trung bình |r| giảm từ 0,08–0,09 xuống khoảng 0,02.
- Không tương quan không đồng nghĩa với độc lập khi phân phối không chuẩn.

## 6. Kết luận

| Mã | Kết quả chính |
|---|---|
| N4 | Log-Sum-Exp đúng ở mọi trường hợp biên đã thử |
| N3 | Với 58 đặc trưng, thuật toán cộng không ảnh hưởng đến nhãn |
| M10c | Isotonic không tốt hơn Temperature hoặc Platt; dễ hỏng ở đuôi |
| E1 | MDLP tương đương equal-frequency 10 khoảng với ít khoảng hơn |
| E2 | PCA giảm Log Loss nhưng làm phân loại kém đi |

Nguồn số liệu: `results/mo_rong/`, sinh bằng `src/run_extensions.py`.
