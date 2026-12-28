# Tối ưu một chiều không dùng đạo hàm

## 1. Bài toán

Tham số làm trơn α, `var_smoothing` và nhiệt độ T đều được tìm trên thang t = log₁₀ của tham số. Hàm mục tiêu J(t) là Log Loss trung bình trên 5 fold cố định. Mỗi lần tính J phải chấm lại mô hình trên cả 5 fold, nên chi phí được đo bằng **số lần gọi hàm**. Ba phương pháp dưới đây chỉ dùng giá trị của J, không dùng đạo hàm.

## 2. Ba phương pháp

**Grid Search** tính J tại mọi điểm của một lưới cho trước. Phương pháp này không giả định gì về hình dạng của J và cho thấy toàn cảnh, nhưng sai số của nghiệm phụ thuộc bước lưới: muốn chính xác hơn 10 lần phải gọi hàm nhiều hơn 10 lần.

**Golden Section Search** thu hẹp khoảng [a; b] chứa cực tiểu. Hai điểm trong c < d chia khoảng theo tỷ lệ vàng g = (√5 − 1)/2 ≈ 0,618. Nếu J(c) < J(d) thì giữ [a; d], ngược lại giữ [c; b]. Vì g² = 1 − g, một trong hai điểm cũ rơi đúng vào vị trí chia của khoảng mới, nên mỗi bước chỉ cần thêm một lần gọi hàm và khoảng co lại còn 0,618 lần. Số lần gọi biết trước:

$$n=2+\left\lceil\frac{\ln(\varepsilon/(b-a))}{\ln g}\right\rceil$$

Với khoảng dài 1 và dung sai ε = 10⁻³, n = 17, không phụ thuộc hàm số.

**Brent dạng có chặn** kết hợp hai cách đi. Ở mỗi bước, thuật toán dựng parabol qua ba điểm tốt nhất và thử nhảy tới đỉnh của nó. Bước này chỉ được nhận khi điểm mới nằm trong khoảng và bước nhảy ngắn hơn một nửa bước trước nữa; nếu không, thuật toán đi một bước khoảng vàng. Gần cực tiểu của hàm trơn, parabol xấp xỉ tốt nên hội tụ nhanh hơn Golden Section. Với hàm không trơn hoặc nhiễu, thuật toán lùi về khoảng vàng.

Phương pháp này tìm cực tiểu. Nó khác với phương pháp Brent tìm nghiệm của phương trình f(x) = 0, vốn kết hợp chia đôi, cát tuyến và nội suy bậc hai ngược.

**Ví dụ.** Golden Section với (x − 2)² trên [0; 5], ba bước:

| Bước | Điểm mới | Giá trị | Khoảng còn lại |
|---:|---:|---:|---|
| Đầu | 1,9098 và 3,0902 | 0,0081 và 1,1885 | [0; 5] |
| 1 | 1,1803 | 0,6718 | [0; 3,0902] |
| 2 | 2,3607 | 0,1301 | [1,1803; 3,0902] |
| 3 | 1,6312 | 0,1360 | [1,1803; 2,3607] |

Sau ba bước, độ dài khoảng là 5g³ = 1,1803 và đã gọi hàm 5 lần.

## 3. Điều kiện dừng và trạng thái

Golden Section và Brent dừng khi đạt dung sai `xatol` hoặc sau 100 bước, và trả về điểm tốt nhất trong các điểm đã tính. Chương trình ghi một trong ba trạng thái:

- **Cực tiểu trong khoảng:** nghiệm không sát hai đầu.
- **Sát biên:** nghiệm cách một đầu không quá 2 lần `xatol`; giá trị thấp hơn có thể nằm ngoài khoảng.
- **Hết số lần lặp:** chưa đạt dung sai.

Không trạng thái nào khẳng định cực tiểu toàn cục, vì hai phương pháp này không có thông tin để kết luận như vậy. Khi thử với một hàm hai đáy trên [−3; 5], cả hai đều dừng ở đáy cao hơn.

Vì lý do đó, quy trình chung gồm bốn bước:

1. Tính J trên lưới thưa bước 0,5 của toàn miền.
2. Xác định mọi khoảng có cực tiểu bên trong lưới, kể cả khi hai điểm lưới kề nhau có giá trị bằng nhau.
3. Nếu điểm lưới thấp nhất nằm ở đầu miền thì mở rộng miền đúng một lần, thêm bốn điểm lưới về phía đó.
4. Tinh chỉnh từng khoảng bằng Golden Section hoặc Brent, rồi so với các điểm ở biên.

Chi phí của bước 1 và 3 được cộng vào tổng số lần gọi hàm của mọi phương pháp.

## 4. Kiểm tra

- Trên sáu hàm đơn đỉnh đã biết nghiệm, gồm cả hàm không trơn |x − 1,3|, hai phương pháp đều đạt đúng dung sai 10⁻², 10⁻³ và 10⁻⁶.
- Brent tự viết khớp `scipy.optimize.minimize_scalar` trên 13 bài toán với 4 mức dung sai: cùng số lần gọi hàm và cùng dãy điểm thử, lệch không quá 10⁻⁷.
- Với hàm đơn điệu, trạng thái trả về là "sát biên". Với hàm trả về NaN, chương trình báo lỗi.

Nguồn: `src/optimization.py`, kiểm tra trong `tests/test_optimization.py`.
