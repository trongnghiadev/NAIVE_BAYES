# Nghiên cứu cải tiến (khám phá)

Chỉ dùng tập huấn luyện. Tập kiểm tra, T1, T2 và mô hình đã khóa không bị đụng tới.

## 1. Kế hoạch, ghi trước khi chạy

**Chống kết quả đẹp giả.** Thử nhiều ý tưởng trên cùng dữ liệu thì luôn có ý tưởng trông tốt do may mắn. Vì vậy 31.714 bài huấn luyện được tách một lần (seed 2027, phân tầng theo nhãn):

- **Phát triển, 70%:** thử mọi ý tưởng, chọn phương án.
- **Xác nhận, 30%:** chấm **một lần**, chỉ cho phương án đã chọn.

Các bài xác nhận từng có mặt trong các phép kiểm định chéo trước đây, nhưng chưa từng được dùng để so các mô hình mới dưới đây.

**Chấm trong phần phát triển:** 5 fold ngẫu nhiên; học bài cũ chấm bài mới với 6 khối và 10 khối.

**Ý tưởng vòng 1**

| Mã | Ý tưởng |
|---|---|
| C0, C1 | Mô hình cuối; bản có trọng số (`report/25`) |
| K5, K20, K40 | C1 với 5, 20, 40 khoảng |
| O10, O20 | Mỗi ô của mỗi biến có hệ số riêng, bị kéo về Naive Bayes |
| P30, P100 | C1 thêm 30 hoặc 100 cặp biến có tương tác mạnh nhất |
| TAN_T, TAN_W | Mỗi biến được phụ thuộc một biến khác (cây Chow-Liu), hiệu chỉnh bằng T hoặc có trọng số |
| AODE_T | Trung bình các mô hình một cha |
| TUOI180, TUOI365 | C1, bài cũ được tính nhẹ hơn |
| đuôi +EM | Ước lượng lại tỷ lệ Popular của lô bài mới, không dùng nhãn |
| M12, M13, GBM | Mốc so sánh: Logistic Regression, Random Forest, Gradient Boosting |

Các vòng sau kết hợp và tinh chỉnh ý tưởng tốt; mọi cấu hình đã thử đều được ghi lại trong `results/nghien_cuu/phat_trien.csv`.

**Quy tắc chọn.** Trong các mô hình họ Naive Bayes, lấy Log Loss 5 fold thấp nhất, với điều kiện so với C0: Macro-F1 5 fold không thấp hơn, và Log Loss gộp không cao hơn ở cả 6 khối lẫn 10 khối.

**Xác nhận.** So phương án được chọn với C0 trên phần xác nhận, mô hình chỉ học từ phần phát triển, theo hai cách: học toàn bộ phần phát triển; và học bài cũ chấm bài mới (6 khối). Mỗi cách xét Log Loss và Macro-F1: bốn kiểm định hoán vị, hiệu chỉnh Holm, mức 0,05. Gọi là **được xác nhận** khi Log Loss tốt hơn có ý nghĩa ở cả hai cách và Macro-F1 không kém có ý nghĩa ở cách nào.

## 2. Phương án được chọn, ghi trước khi mở phần xác nhận

Sau tám vòng, quy tắc chọn cho **TB_3**: trung bình log-odds của ba mô hình K20_S5_HB, K20_S8_HB và K20_S12. Chưa có con số nào trên phần xác nhận được tính.

Mốc tham khảo cũng được chấm ở phần xác nhận nhưng không kiểm định: TB_3+N50, C0+N50, C1, K20, K20_S8_HB, M12, M13, GBM, GBM_HB.

## 3. Câu hỏi bổ sung, ghi trước khi chạy

Phần xác nhận cho kết quả hai mặt: TB_3 tốt hơn hẳn khi chia ngẫu nhiên, nhưng chỉ ngang C0 khi học bài cũ chấm bài mới. Chia 6 khối nghĩa là mô hình không được cập nhật trong khoảng bốn tháng. Câu hỏi: **nếu học lại mỗi 30 ngày thì lợi thế có còn không?**

- Dùng cả 31.714 bài huấn luyện. Bỏ 90 ngày đầu để có bài học; sau đó cứ 30 ngày học lại bằng mọi bài cũ hơn và chấm 30 ngày kế tiếp.
- Hai mức trễ: 0 ngày, và 30 ngày (bài mới đăng chưa biết số chia sẻ cuối cùng nên chưa dùng để học).
- Mô hình: C0, TB_3, mốc M13 và GBM_HB. Ba cách đặt tỷ lệ nền: giữ nguyên, N50, G60.
- Xem hiệu gộp với C0 và khoảng tin cậy bootstrap theo ngày, cùng số kỳ tốt hơn.

Phần xác nhận đã mở nên đây là kết quả khám phá, không phải xác nhận.

## 4. Các phép thử độ bền, ghi trước khi chạy

1. **Tần suất học lại:** 30, 60, 120, 180 ngày, không trễ.
2. **Gỡ từng thành phần** khi học lại mỗi 30 ngày: C0, C1, K20, K20_S8, K20_S8_HB, TB_3.
3. **Chia lại 70/30 với năm hạt giống khác**, để biết kết quả chia ngẫu nhiên có phụ thuộc một lần chia hay không.
4. **Xáo nhãn phần học:** nếu không rò rỉ nhãn, AUC trên phần chấm phải gần 0,5.
5. **Xáo từng nhóm biến** của phần chấm: Log Loss tăng bao nhiêu thì mô hình dựa vào nhóm đó bấy nhiêu.
