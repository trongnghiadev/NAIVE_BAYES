# Biến đổi phân phối cho nhánh Gaussian

## 1. Các phép biến đổi

Trong 58 đặc trưng gốc có 44 biến số và 14 biến nhị phân. Các phép biến đổi sau chỉ áp dụng cho biến số; biến nhị phân giữ nguyên.

- **Chuẩn hóa:** trừ trung bình và chia cho độ lệch chuẩn. Biến có phương sai bằng 0 trên phần học chỉ được trừ trung bình.
- **Log1p:** ln(1 + x) cho 14 biến đếm hoặc lượt chia sẻ không âm, cố định trước theo bản chất của biến. Ba biến từ khóa có giá trị âm không nằm trong danh sách này. Sau đó chuẩn hóa cả 44 biến số.
- **Yeo-Johnson [6]:** phép biến đổi lũy thừa dùng được cho cả giá trị âm, áp dụng cho 44 biến số rồi chuẩn hóa.

Với u = ln(1 + |x|), đặt μ = λ khi x ≥ 0 và μ = 2 − λ khi x < 0. Hai nhánh của phép Yeo-Johnson có cùng dạng:

$$T_\lambda(x)=\operatorname{sign}(x)\,\frac{e^{\mu u}-1}{\mu},\qquad T_\lambda(x)=\operatorname{sign}(x)\,u\ \text{ khi } \mu=0$$

Tử số được tính bằng hàm `expm1`. Khi μ gần 0, tức λ gần 0 hoặc 2, tính trực tiếp e^{μu} − 1 trừ hai số gần bằng nhau và mất chữ số có nghĩa; `expm1` tránh được việc này.

Tham số λ của từng biến cực đại hóa log-likelihood, đã bỏ hằng số:

$$\ell(\lambda)=-\frac n2\ln\operatorname{Var}\big(T_\lambda(x)\big)+(\lambda-1)\sum_{k=1}^{n}\operatorname{sign}(x_k)\ln(1+|x_k|)$$

Số hạng thứ hai đến từ Jacobian của phép biến đổi. Nghiệm được tìm bằng phương pháp Brent có chặn (thư viện SciPy), trên khoảng λ mà mọi số mũ |μu| không vượt 300 để tránh tràn số. Mọi tham số chỉ học từ phần huấn luyện của từng fold. Kiểm tra tự động xác nhận rằng thay đổi dữ liệu của fold kiểm định không làm đổi tham số nào.

## 2. Độ lệch trước và sau biến đổi

**Bảng 1. Độ lệch của 44 biến số trên tập huấn luyện**

| Phép biến đổi | Số biến có \|độ lệch\| > 1, Unpopular | Số biến có \|độ lệch\| > 1, Popular | Trung vị \|độ lệch\|, Unpopular | Trung vị \|độ lệch\|, Popular |
|---|---:|---:|---:|---:|
| Dữ liệu gốc | 29 | 30 | 1,76 | 1,74 |
| Log1p (14 biến) | 27 | 27 | 1,25 | 1,38 |
| Yeo-Johnson | 2 | 4 | 0,15 | 0,15 |

Chuẩn hóa không làm đổi độ lệch nên không có dòng riêng. Số liệu trong bảng dùng tham số học trên cả tập huấn luyện, chỉ để mô tả.

**Bảng 2. Độ lệch chung hai lớp của một số biến**

| Biến | Gốc | Log1p | Yeo-Johnson | λ |
|---|---:|---:|---:|---:|
| `num_hrefs` | 4,05 | -0,21 | 0,01 | 0,07 |
| `kw_min_max` | 10,58 | -0,11 | -0,06 | 0,02 |
| `self_reference_avg_sharess` | 17,94 | -1,31 | -0,09 | 0,21 |
| `kw_avg_avg` | 6,27 | -8,40 | 0,63 | 0,37 |
| `kw_avg_max` | 0,61 | -5,31 | -0,06 | 0,68 |
| `kw_max_max` | -2,63 | -7,18 | -1,76 | 2,91 |
| `n_non_stop_words` | -5,55 | -5,55 | -5,55 | 48,67 |

Log1p có hiệu quả khi biến gần với phân phối log-chuẩn (λ gần 0), như `num_hrefs` và `kw_min_max`. Với `kw_avg_avg`, `kw_avg_max` và `kw_max_max`, Log1p nén quá mạnh và tạo ra đuôi trái dài hơn đuôi ban đầu. Trong 14 biến được áp dụng, số biến có độ lệch tuyệt đối trên 1 chỉ giảm từ 13 xuống 11. Yeo-Johnson chọn mức nén riêng cho từng biến nên tránh được việc này.

Khi tính chung hai lớp, hai biến vẫn lệch mạnh sau Yeo-Johnson (riêng lớp Popular còn thêm `kw_max_avg` và `LDA_01`):

- `n_non_stop_words` chỉ nhận giá trị 0 (bài không có nội dung) hoặc rất gần 1. Phép biến đổi đơn điệu không thay đổi được hình dạng của phân phối có hai cụm như vậy.
- `kw_max_max` có 76,1% số bài cùng một giá trị.

Độ lệch gần 0 không có nghĩa là phân phối chuẩn. Chẳng hạn `kw_min_min` có độ lệch 0,57 sau biến đổi, nhưng 57,8% số bài vẫn cùng một giá trị. Tác động lên mô hình phải đánh giá bằng kiểm định chéo, trong đó cấu hình Yeo-Johnson được so với cấu hình chỉ chuẩn hóa.

## 3. Đối chiếu với scikit-learn

Trên cả 44 biến, λ tự tính lệch so với `PowerTransformer` của scikit-learn không quá 4×10⁻⁶, và giá trị sau chuẩn hóa lệch không quá 8×10⁻⁷. Không biến nào phải loại khỏi phép so sánh.

Hai biến có |λ| lớn hơn 10: `n_non_stop_words` (48,67) và `global_rate_negative_words` (−29,28). Nguyên nhân ở hai biến khác nhau:

- `global_rate_negative_words` có giá trị lớn nhất chỉ 0,185. Khi mọi giá trị nằm gần 0, ln(1 + x) rất nhỏ nên cần |λ| lớn để tạo ra độ cong đáng kể.
- `n_non_stop_words` gần như chỉ nhận 0 hoặc 1. Gọi p là tỷ lệ bài bằng 0. Khi λ lớn, log-likelihood trên mỗi mẫu xấp xỉ ln λ − pλ ln 2 cộng một hằng số, nên đạt cực đại tại λ ≈ 1/(p ln 2). Với p = 940/31.714, công thức cho 48,67, trùng với λ tìm được. Như vậy λ ở đây do tỷ lệ bài không có nội dung quyết định, không phản ánh hình dạng của một phân phối liên tục.

Trên 5 fold, λ của `n_non_stop_words` dao động từ 47,47 đến 49,60, còn λ của `global_rate_negative_words` từ −29,50 đến −28,93.

Nguồn số liệu: `results/tien_xu_ly/`, sinh bằng `src/preprocessing.py`.
