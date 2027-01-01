# Tối ưu ngưỡng quyết định và nested cross-validation

## 1. Tìm ngưỡng τ

Mô hình đoán Popular khi xác suất đã hiệu chỉnh P(1|x) ≥ τ. Mặc định τ = 0,5; ở đây τ được chọn để tối đa hóa Macro-F1.

Macro-F1 chỉ đổi giá trị khi τ đi qua một xác suất có trong dữ liệu, nên là hàm bậc thang. Đạo hàm bằng 0 gần khắp nơi và hàm có rất nhiều cực đại địa phương nhỏ, do đó Brent và Golden Section không phù hợp. Thay vào đó, thuật toán sắp xếp xác suất, gộp các bài có xác suất bằng nhau rồi cập nhật TP, FP, FN, TN bằng tổng tích lũy. Với m xác suất khác nhau có đúng m + 1 cách cắt, gồm cả đoán toàn Popular và toàn Unpopular. Chi phí là O(n log n), do bước sắp xếp.

Các quy ước được cố định trước khi chạy: ngưỡng nằm giữa hai xác suất kề nhau; khi Macro-F1 bằng nhau thì lấy ngưỡng gần 0,5 nhất, sau đó lấy ngưỡng nhỏ hơn. Kết quả khớp cách thử vét cạn trên 30 bộ dữ liệu nhỏ, trong đó một nửa có nhiều xác suất trùng nhau.

## 2. Quy trình chọn mô hình

Mười ứng viên được cố định trước: M3, M5 và M6 với 3/5/7/10 khoảng, M11. Tất cả dùng tham số làm trơn mặc định và Temperature Scaling. Trên một phần học và các fold của nó, quy trình gồm:

1. Tạo log-odds ngoài fold cho từng ứng viên; tính Macro-F1 từng fold ở ngưỡng 0,5.
2. Tính Log Loss sau hiệu chỉnh. T dùng cho một fold được ước lượng từ các fold còn lại, nên không có dự đoán nào vừa dùng để tìm T vừa dùng để chấm T.
3. Lấy cấu hình có Macro-F1 cao nhất và độ lệch chuẩn s giữa các fold của nó. Trong các cấu hình kém không quá s, chọn cấu hình có Log Loss thấp nhất.
4. Ước lượng T, rồi chọn τ, trên toàn bộ dự đoán ngoài fold của cấu hình được chọn.

Trong **nested CV**, quy trình này chạy bên trong phần học của từng fold ngoài với 3 fold trong (phân tầng, seed 42). Fold ngoài chỉ dùng để chấm. **Mô hình cuối** được chọn bằng đúng quy trình đó, chạy trên 5 fold của toàn tập huấn luyện.

## 3. Kết quả nested CV

**Bảng 1. Lựa chọn ở vòng trong và kết quả trên fold ngoài**

| Fold ngoài | Cấu hình được chọn | T | τ | Macro-F1 tại 0,5 | Macro-F1 tại τ | Log Loss |
|---:|---|---:|---:|---:|---:|---:|
| 1 | M6, 10 khoảng | 3,82 | 0,499 | 0,6547 | 0,6537 | 0,6238 |
| 2 | M6, 10 khoảng | 3,83 | 0,498 | 0,6421 | 0,6427 | 0,6276 |
| 3 | M6, 10 khoảng | 3,84 | 0,514 | 0,6526 | 0,6540 | 0,6242 |
| 4 | M6, 10 khoảng | 3,89 | 0,508 | 0,6399 | 0,6407 | 0,6343 |
| 5 | M6, 10 khoảng | 3,84 | 0,515 | 0,6445 | 0,6475 | 0,6272 |
| **Trung bình** | | 3,84 | 0,507 | **0,6467** | **0,6477** | **0,6274** |

Cả năm fold ngoài đều chọn M6 equal-frequency 10 khoảng. Cấu hình này vừa có Macro-F1 cao nhất vừa có Log Loss sau hiệu chỉnh thấp nhất trong mọi lần chọn, nên kết quả không phụ thuộc vào mức dung sai s.

Phần trước đã chọn 3 khoảng cho nhánh Categorical vì so Log Loss **trước** hiệu chỉnh. Khi so sau hiệu chỉnh, lợi thế đó mất đi: 10 khoảng có Log Loss 0,627 so với 0,635 của 3 khoảng. Tiêu chí so sau hiệu chỉnh được bổ sung vào kế hoạch khi đã biết kết quả này của M10 trên tập huấn luyện, nhưng trước khi chạy nested CV và trước khi chấm tập kiểm thử. Nested CV không loại bỏ được ảnh hưởng của việc thiết kế quy tắc sau khi đã xem dữ liệu huấn luyện; chỉ tập kiểm thử làm được điều đó.

## 4. Ước lượng lạc quan và nested CV

**Bảng 2. Bốn cách ước lượng cùng một quy trình, trung bình 5 fold**

| Cách ước lượng | Macro-F1 | Độ lệch chuẩn giữa fold | Log Loss |
|---|---:|---:|---:|
| Chọn và chấm trên cùng 5 fold, tại τ | 0,6485 | 0,0067 | 0,6274 |
| Chọn và chấm trên cùng 5 fold, tại 0,5 | 0,6467 | 0,0065 | 0,6274 |
| Nested CV, tại τ | 0,6477 | 0,0062 | 0,6274 |
| Nested CV, tại 0,5 | 0,6467 | 0,0065 | 0,6274 |

Phần lạc quan chỉ khoảng 0,0008 Macro-F1. Có hai lý do. Thứ nhất, mọi vòng đều chọn cùng một cấu hình nên việc chọn mô hình không tạo thêm sai lệch ở đây. Thứ hai, T và τ chỉ là hai tham số được học từ hơn 25.000 bài. Mức chênh này không nói rằng nested CV là thừa: trước khi chạy không thể biết nó nhỏ.

## 5. Ngưỡng tối ưu có giúp ích không?

**Bảng 3. Thay đổi Macro-F1 khi dùng τ thay cho 0,5, trung bình 5 fold ngoài**

| Ứng viên (đã hiệu chỉnh) | Macro-F1 tại 0,5 | Tăng khi chọn và chấm cùng chỗ | Tăng khi τ chọn ở vòng trong | Số fold tăng |
|---|---:|---:|---:|---:|
| M3 | 0,6185 | +0,0201 | **+0,0196** | 5/5 |
| M5, 3 khoảng | 0,6228 | +0,0011 | +0,0005 | 3/5 |
| M5, 5 khoảng | 0,6251 | +0,0012 | 0,0000 | 3/5 |
| M5, 7 khoảng | 0,6248 | +0,0023 | +0,0004 | 3/5 |
| M5, 10 khoảng | 0,6321 | +0,0010 | −0,0016 | 1/5 |
| M6, 3 khoảng | 0,6405 | +0,0004 | −0,0016 | 1/5 |
| M6, 5 khoảng | 0,6431 | +0,0015 | −0,0009 | 1/5 |
| M6, 7 khoảng | 0,6448 | +0,0005 | +0,0006 | 3/5 |
| **M6, 10 khoảng** | 0,6467 | +0,0017 | **+0,0010** | 4/5 |
| M11 | 0,6466 | +0,0003 | −0,0007 | 1/5 |

![Macro-F1 theo ngưỡng](../results/nested/nguong.png)

**Hình 1. Trái: Macro-F1 theo τ, dấu sao là ngưỡng tốt nhất. Phải: mức tăng của từng ứng viên theo hai cách ước lượng.**

Với mô hình được chọn, **tối ưu ngưỡng gần như không có tác dụng**: mức tăng 0,0010 nhỏ hơn độ lệch chuẩn của chính nó giữa các fold (0,0014). Đường cong Macro-F1 phẳng quanh 0,5, nên vị trí chính xác của τ ít quan trọng. Ngưỡng τ chỉ đánh đổi giữa hai lớp: F1 của lớp Popular giảm từ 0,676 xuống 0,672, còn F1 của lớp Unpopular tăng.

Kết quả này có thể giải thích được. Hai lớp gần cân bằng (53,4% Popular) và xác suất của M6 sau hiệu chỉnh không lệch hẳn về một phía, nên 0,5 đã gần ngưỡng tốt nhất. Ở bảy trong mười ứng viên, mức tăng đo cùng chỗ là dương nhưng mức tăng lồng âm hoặc nhỏ hơn một nửa mức đó; nếu chỉ báo cáo cách đo thứ nhất sẽ kết luận sai rằng τ luôn có ích.

M3 là ngoại lệ: τ nâng Macro-F1 từ 0,618 lên 0,638 ở cả 5 fold. Xác suất của M3 lệch hẳn về phía Unpopular, và Temperature Scaling chỉ đổi thang nên không sửa được độ lệch này. τ ở đây làm việc tương tự tham số B của Platt.

## 6. Mô hình cuối dự kiến

Quy trình trên toàn tập huấn luyện chọn **M6 equal-frequency 10 khoảng, α = 1, T = 3,817, τ = 0,508**. Đây là M9. Bốn ứng viên khác cũng nằm trong mức dung sai s = 0,0065 (M6 với 3, 5, 7 khoảng và M11) nhưng có Log Loss cao hơn. Khoảng cách Macro-F1 với M11 chỉ 0,0001, nên không thể nói M6 phân loại tốt hơn M11; M6 được chọn nhờ Log Loss (0,627 so với 0,635).

M9 vẫn kém Logistic Regression (Macro-F1 0,654; Log Loss 0,622) trên cùng 5 fold.

## 7. Trả lời RQ4, phần ngưỡng

Giả thuyết H4b (ngưỡng tối ưu cải thiện Macro-F1 so với 0,5) **chưa được ủng hộ** với mô hình được chọn trên kiểm định chéo. Nó chỉ đúng rõ rệt với M3, mô hình có xác suất lệch. Kết luận cuối cần kiểm định trên tập kiểm thử, trong đó cặp "M9 và chính nó ở 0,5" đã được chỉ định trước.

Nguồn số liệu: `results/nested/`, sinh bằng `src/run_nested_cv.py`.
