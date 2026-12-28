# So sánh Grid Search, Golden Section và Brent; tối ưu tham số làm trơn

## 1. Thiết kế

Bốn hàm mục tiêu của phần này đều là Log Loss trung bình trên cùng 5 fold, theo t = log₁₀ của tham số:

| Hàm mục tiêu | Mô hình | Miền của t | Vai trò |
|---|---|---|---|
| α, equal-frequency 3 khoảng | Nhánh Categorical được chọn | [−4; 5] | Chính (M7) |
| α, equal-frequency 10 khoảng | Categorical | [−4; 5] | Đối chứng |
| α, equal-width 10 khoảng | Categorical | [−4; 5] | Hàm nhiều cực trị |
| `var_smoothing`, Yeo-Johnson | Gaussian | [−12; 3] | M4 |

Hàm mục tiêu của nhiệt độ T được trình bày ở phần hiệu chỉnh xác suất.

Ba phương pháp dùng chung lưới thưa bước 0,5 trên toàn miền, cùng các khoảng cực tiểu suy ra từ lưới và cùng dung sai 10⁻³. Grid Search tinh chỉnh bằng lưới bước 10⁻³ trên cả khoảng (lưới đặc). Vì lưới đặc tốn kém hơn mức cần thiết, phần này thêm một mốc thứ hai là **lưới nhiều tầng**: bước 0,1 trong khoảng, rồi 0,01 và 0,001 quanh điểm tốt nhất của tầng trước. Tổng số lần gọi hàm luôn gồm cả lưới thưa. Những phần không phụ thuộc tham số (biên khoảng, bảng đếm, độ lệch bình phương) được tính sẵn, nên một lần gọi J mất khoảng 5–13 mili giây; kết quả trùng với cách huấn luyện lại từ đầu.

## 2. Hình dạng của hàm mục tiêu

![J(t) và Macro-F1](../results/toi_uu/o1_khao_sat.png)

**Hình 1. Log Loss và Macro-F1 theo tham số.** Nền xám là phần khảo sát thêm ngoài miền ban đầu.

- Với α nhỏ, J gần như phẳng, vì α không đáng kể so với hơn 11.000 bài của mỗi lớp trong phần học.
- Với α hoặc `var_smoothing` rất lớn, các phân phối có điều kiện của hai lớp tiến về giống nhau, mô hình tiến về M0b và chỉ đoán lớp đa số.
- Trên lưới, ba hàm có một đáy trong miền. Equal-width thì khác: J giảm tới đáy ở t ≈ 2,5, tăng lên 0,906 ở t = 3,5 rồi lại giảm.

**Nghiệm suy biến của equal-width.** Giá trị thấp nhất trong miền nằm ở biên t = 5, với Log Loss 0,697 và Macro-F1 0,348: mô hình đoán mọi bài là Popular. Sau khi mở rộng miền một lần, đáy này nằm ở t = 5,70 với Log Loss 0,6904, thấp hơn M0b (0,6909) chỉ 0,0005, và mô hình vẫn đoán toàn Popular.

Quy tắc ban đầu coi một nghiệm là suy biến khi nó vẫn ở biên hoặc có Log Loss không tốt hơn M0b. Quy tắc này **không loại được** nghiệm ở t = 5,70, vì nghiệm nằm trong khoảng và tốt hơn M0b một chút. Điều kiện thứ ba, "mô hình chỉ đoán một lớp ở mọi fold", và mức mở rộng 2 đơn vị log₁₀ được bổ sung **sau khi đã thấy kết quả này**, nên không phải là quy tắc đặt trước. Việc bổ sung có cơ sở: ngay từ khảo sát ban đầu, trước khi chạy thí nghiệm này, nghiệm chỉ đoán lớp đa số của equal-width đã được xếp là suy biến; điều kiện mới chỉ viết rõ định nghĩa đó. Nó không ảnh hưởng đến ba hàm mục tiêu còn lại.

Đáy còn lại của equal-width ở t = 2,515 có Log Loss 0,713, kém M0b, nên cũng không đạt yêu cầu và chỉ được báo cáo như một cực tiểu địa phương. Như vậy **equal-width 10 khoảng không có nghiệm nào đạt yêu cầu** trong miền đã khảo sát. Hàm này vẫn được giữ trong so sánh để kiểm tra các phương pháp trên hàm nhiều cực trị.

## 3. Kết quả so sánh

**Bảng 1. Các phương pháp với cùng miền, cùng fold và dung sai 10⁻³**

| Hàm mục tiêu | Phương pháp | t tìm được | Log Loss | Macro-F1 | Lưới thưa | Khoảng chứa nghiệm | Tổng số lần gọi |
|---|---|---:|---:|---:|---:|---:|---:|
| α, equal-frequency 3 | Lưới đặc | 3,987 | 0,6422 | 0,618 | 19 | 999 | 1.018 |
| | Lưới nhiều tầng | 3,987 | 0,6422 | 0,618 | 19 | 45 | 64 |
| | Golden Section | 3,987 | 0,6422 | 0,618 | 19 | 17 | 36 |
| | Brent | 3,987 | 0,6422 | 0,618 | 19 | 8 | **27** |
| α, equal-frequency 10 | Lưới đặc | 3,584 | 0,6306 | 0,635 | 19 | 999 | 1.018 |
| | Lưới nhiều tầng | 3,584 | 0,6306 | 0,635 | 19 | 45 | 64 |
| | Golden Section | 3,584 | 0,6306 | 0,635 | 19 | 17 | 36 |
| | Brent | 3,584 | 0,6306 | 0,635 | 19 | 8 | **27** |
| α, equal-width 10 | Lưới đặc | 2,515 | 0,7133 | 0,615 | 23 | 999 | 2.021 |
| | Lưới nhiều tầng | 2,515 | 0,7133 | 0,615 | 23 | 45 | 113 |
| | Golden Section | 2,515 | 0,7133 | 0,615 | 23 | 17 | 57 |
| | Brent | 2,515 | 0,7133 | 0,615 | 23 | 10 | **42** |
| `var_smoothing` | Lưới đặc | 0,389 | 0,6620 | 0,600 | 31 | 999 | 1.030 |
| | Lưới nhiều tầng | 0,389 | 0,6620 | 0,600 | 31 | 45 | 76 |
| | Golden Section | 0,388 | 0,6620 | 0,600 | 31 | 17 | 48 |
| | Brent | 0,389 | 0,6620 | 0,600 | 31 | 8 | **39** |

Với equal-width, lưới thưa có thêm 4 điểm do mở rộng miền, và tổng số lần gọi gồm cả khoảng quanh nghiệm suy biến.

Bốn cách cho cùng nghiệm trong phạm vi dung sai và cùng Log Loss đến sáu chữ số thập phân. Riêng bước tinh chỉnh, Brent cần 8–10 lần gọi, Golden Section luôn cần 17. Tính cả lưới thưa, Brent tiết kiệm 19–26% so với Golden Section.

Mức lợi so với Grid Search phụ thuộc mạnh vào mốc so sánh. So với lưới đặc, số lần gọi hàm giảm 26–48 lần với Brent và 21–35 lần với Golden Section. So với lưới nhiều tầng, mức giảm chỉ còn 1,9–2,7 lần với Brent và 1,6–2,0 lần với Golden Section. Mốc thứ hai công bằng hơn, vì lưới nhiều tầng cũng dựa trên giả định có một đáy trong khoảng như hai phương pháp kia.

Thời gian chỉ để tham khảo: trung vị 5 lần chạy của Brent là 0,3–0,5 giây, Golden Section 0,3–0,6 giây, lưới đặc 6–23 giây; lưới nhiều tầng không được đo. Phép đo thực hiện trong container Docker trên CPU Intel Core i5-10300H, không có container nào khác đang chạy.

## 4. Độ nhạy và những trường hợp Brent không có lợi thế

![Sai lệch theo chi phí](../results/toi_uu/o1_do_nhay.png)

**Hình 2. Sai lệch Log Loss so với tham chiếu theo tổng số lần gọi hàm.** Golden Section và Brent dùng `xatol` từ 10⁻¹ đến 10⁻⁴; lưới đều dùng bước từ 0,5 đến 0,02. Sai lệch dưới 10⁻¹⁰ được vẽ tại 10⁻¹⁰.

- **Khi cần độ chính xác cao,** Brent rẻ nhất trên cả bốn hàm. Lưới đều một tầng cần 451–751 lần gọi vẫn còn sai lệch cỡ 10⁻⁶.
- **Khi chỉ cần kết quả đủ dùng,** lưới thưa 19–31 lần gọi có thể đã chấp nhận được: sai lệch Log Loss của nó từ 0,00002 đến 0,0012 trên bốn hàm này. Mức đó nhỏ hơn độ lệch chuẩn giữa các fold của M4 và M7 (0,003–0,004), nhưng đây chỉ là so sánh về độ lớn. Độ lệch chuẩn giữa các fold phản ánh độ khó khác nhau của từng fold, còn hai giá trị tham số được chấm trên cùng các fold; muốn kết luận sai lệch có đáng kể hay không phải so theo cặp. Sai lệch cũng phụ thuộc vị trí đáy so với điểm lưới, nên không có mức bảo đảm cho hàm khác.
- **So với Golden Section,** Brent tiết kiệm 9–15 lần gọi, tức khoảng 0,1 giây với hàm mục tiêu này. Mức tiết kiệm chỉ đáng kể khi mỗi lần gọi hàm tốn kém.
- **Bỏ bước khảo sát lưới,** Brent chạy thẳng trên toàn miền chỉ cần 11–14 lần gọi và Golden Section cần 21–22, và cả hai vẫn tìm đúng bốn nghiệm trên. Nhưng với equal-width, cả hai chỉ báo "cực tiểu trong khoảng" trong khi biên của miền có Log Loss thấp hơn. Khảo sát lưới là chi phí để phát hiện điều này, không phải để tìm nghiệm chính xác hơn.

## 5. Mô hình sau tối ưu (M4, M7)

**Bảng 2. Trước và sau tối ưu (trung bình 5 fold)**

| Mô hình | Tham số | Macro-F1 | ROC-AUC | Log Loss | Brier | ECE |
|---|---|---:|---:|---:|---:|---:|
| M3 | `var_smoothing` = 10⁻⁹ | 0,618 | 0,682 | 1,368 | 0,304 | 0,267 |
| M4 | `var_smoothing` = 10^0,389 | 0,600 | 0,664 | 0,662 | 0,235 | 0,071 |
| M6, 3 khoảng | α = 1 | 0,641 | 0,690 | 0,821 | 0,259 | 0,178 |
| **M7** (3 khoảng) | α = 10^3,987 | 0,618 | 0,680 | 0,642 | 0,226 | 0,031 |
| M6, 10 khoảng | α = 1 | 0,647 | 0,702 | 0,885 | 0,262 | 0,194 |
| M7, 10 khoảng | α = 10^3,584 | 0,635 | 0,697 | 0,631 | 0,220 | 0,026 |

Tối ưu làm Log Loss giảm mạnh ở cả 5 fold và đưa cả ba mô hình xuống dưới mức 0,691 của M0b. Đổi lại, **Macro-F1 và ROC-AUC đều giảm ở cả 5 fold**: Macro-F1 giảm 0,019 với M4, 0,023 với M7 và 0,012 với bản 10 khoảng. α lớn kéo các xác suất có điều kiện về phân phối đều. Mô hình bớt tự tin, nhưng thông tin phân biệt hai lớp cũng yếu đi.

Tham số tốt cho Log Loss không phải là tham số tốt cho phân loại. Với `var_smoothing`, Macro-F1 cao nhất trên lưới là 0,630 tại t = −1,5, nơi Log Loss còn 0,992.

Các chỉ số của M4 và M7 là **ước lượng lạc quan**, vì tham số được chọn trên chính 5 fold dùng để chấm. Bản chọn α bên trong phần học của từng fold được trình bày ở phần hiệu chỉnh xác suất.

## 6. Trả lời RQ3

Giả thuyết H3 được ủng hộ trên các hàm mục tiêu đã thử: Golden Section và Brent đạt cùng Log Loss với ít lần gọi hàm hơn, đã tính cả chi phí khảo sát. Độ lớn của lợi ích tùy mốc so sánh:

- **So với lưới đặc bước 10⁻³,** hai phương pháp cần 27–57 lần gọi thay vì hơn 1.000, tức giảm hàng chục lần.
- **So với lưới nhiều tầng,** số lần gọi chỉ giảm 1,6–2,7 lần (64–113 xuống 27–57). Với hàm mục tiêu tốn khoảng 10 mili giây mỗi lần gọi, chênh lệch này dưới một giây.

Hai giới hạn đi kèm:

- Kết luận dựa trên độ chính xác 10⁻³ của nghiệm. Nếu chấp nhận sai lệch Log Loss cỡ 0,001, lưới thưa một mình rẻ hơn cả hai trên bốn hàm này, nhưng không có gì bảo đảm sai lệch luôn nhỏ như vậy.
- Hai phương pháp không tự phát hiện hàm nhiều cực trị hoặc nghiệm suy biến. Việc đó cần lưới khảo sát và cần theo dõi Macro-F1 song song.

Nguồn số liệu: `results/toi_uu/`, sinh bằng `src/run_optimization.py`.
