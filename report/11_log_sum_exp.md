# Tính xác suất hậu nghiệm bằng Log-Sum-Exp

## 1. Vấn đề của phép nhân trực tiếp

Naive Bayes nhân xác suất tiên nghiệm với xác suất của từng đặc trưng. Với 58 đặc trưng, tích này có thể rất nhỏ. Số dấu phẩy động IEEE 754 chỉ biểu diễn được số dương đến một mức nhất định:

| Kiểu số | Số dương nhỏ nhất | Tích bị làm tròn về 0 khi không quá | Mức đó trong thang log tự nhiên |
|---|---:|---:|---:|
| float64 | 2⁻¹⁰⁷⁴ ≈ 4,9×10⁻³²⁴ | 2⁻¹⁰⁷⁵ | −745,1 |
| float32 | 2⁻¹⁴⁹ ≈ 1,4×10⁻⁴⁵ | 2⁻¹⁵⁰ | −104,0 |

Tích nhỏ hơn mức này bị làm tròn thành 0; hiện tượng đó gọi là underflow. Nếu tích của cả hai lớp đều bằng 0 thì bước chuẩn hóa thành 0/0 và không có kết quả. Ví dụ, (10⁻⁶)⁵⁸ = 10⁻³⁴⁸ nằm ngoài phạm vi của float64.

## 2. Chuyển sang miền log

Điểm log của lớp c là tổng thay cho tích:

$$s_c=\log P(c)+\sum_i\log P(x_i\mid c)$$

Xác suất hậu nghiệm cần log của tổng các exp(s_c). Tính trực tiếp exp(s_c) sẽ gặp lại đúng vấn đề cũ, nên phải trừ điểm lớn nhất trước:

$$m=\max_c s_c,\qquad L=m+\log\sum_c\exp(s_c-m),\qquad \log P(c\mid x)=s_c-L$$

Phép dịch này đúng về mặt toán học vì exp(m) là thừa số chung của mọi số hạng. Về mặt số học, số hạng lớn nhất luôn bằng exp(0) = 1, nên với hai lớp tổng luôn nằm trong đoạn từ 1 đến 2: không tràn số và không bằng 0.

**Ví dụ.** Với s = (−1000; −1001), exp(−1000) bằng 0 ở float64 nên cách tính thẳng cho 0/0. Với phép dịch, m = −1000 và tổng bằng 1 + e⁻¹ = 1,367879. Từ đó L = −1000 + 0,313262 = −999,686738, và xác suất hai lớp là 0,731059 và 0,268941.

## 3. Cài đặt

Log-Sum-Exp được viết lại trong `src/numerical.py` và là nơi duy nhất thực hiện phép tính này; ba nhánh Naive Bayes đều gọi từ đây. Ba điểm đáng chú ý:

- **Log hậu nghiệm được tính bằng (s_c − m) − log Σ exp(s_c − m).** Cách này không cộng m vào L rồi lại trừ ra, nên không mất chữ số khi |m| lớn.
- **Kiểu số được giữ nguyên.** Khi trộn float32 với float64, NumPy tự nâng lên float64 và phép so sánh hai kiểu số mất ý nghĩa. Vì vậy các hàm gộp thừa số từ chối hai đầu vào khác kiểu.
- **Mọi điểm bằng −∞** nghĩa là mô hình gán xác suất 0 cho cả hai lớp. Hậu nghiệm khi đó không xác định, nên hàm báo lỗi. Khi người gọi truyền sẵn xác suất tiên nghiệm làm phương án dự phòng, hàm dùng giá trị này kèm cảnh báo.

Để đối chứng, chương trình có thêm hai cách tính khác: phép nhân trực tiếp ở float32 hoặc float64, và phép tính tham chiếu 50 chữ số bằng thư viện mpmath, có số mũ không bị giới hạn như float64.

## 4. Kiểm tra

- Trên dữ liệu ngẫu nhiên, Log-Sum-Exp khớp `scipy.special.logsumexp` và log hậu nghiệm khớp `scipy.special.log_softmax` với sai lệch ở mức sai số làm tròn.
- Ở cả hai kiểu số, mọi bước đều trả về đúng kiểu của đầu vào.
- Tích của 1.074 thừa số 1/2 ở float64 còn khác 0, thêm một thừa số nữa thì bằng 0; ở float32 mốc này là 149 thừa số.
- Sau khi chuyển các mô hình sang dùng hàm chung, chạy lại toàn bộ kết quả của Gaussian, Categorical, Mixed NB và các mô hình đối chứng cho ra file giống hệt từng byte, trừ file thời gian.

Miền log bảo vệ phép tính xác suất, không thay đổi mô hình. Mức độ cần thiết trên dữ liệu này được đo ở phần tiếp theo.
