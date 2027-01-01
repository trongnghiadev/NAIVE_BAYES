# Bài gần 1.400 lượt chia sẻ: cải thiện hay từ chối kết luận (khám phá)

Nối tiếp `report/29`. Chỉ dùng tập huấn luyện; tập kiểm tra, T1, T2 và mô hình đã khóa không bị đụng tới.

## 1. Kế hoạch, ghi trước khi chạy

**Phần A. Đoán trực tiếp vùng gần ngưỡng**

| Mã | Ý tưởng |
|---|---|
| NN3, NN5 | Học NB chọn biến với 3 ngưỡng (1.000; 1.400; 2.000) hoặc 5 ngưỡng (700; 1.000; 1.400; 2.000; 4.000), lấy trung bình log-odds rồi hiệu chỉnh lại theo nhãn 1.400. Một bài sát ngưỡng này thì không sát ngưỡng khác |
| CHUNG_VUNG | NB chọn biến chung, cộng thêm một NB chọn biến chỉ học bài có 1.000–1.999 lượt chia sẻ; hai hệ số học ngoài fold |
| VUNG_NB, VUNG_GBM, GBM_L | Chẩn đoán: mô hình chỉ học vùng 1.000–1.999 (Naive Bayes, Gradient Boosting) và Gradient Boosting học mọi bài. Nếu cả ba không tách được vùng này thì các biến hiện có gần như không chứa tín hiệu ở đó |

Chỉ số chính của vùng gần ngưỡng: AUC trên bài có 1.200–1.699 lượt chia sẻ, 5 fold phần phát triển. Chọn NN3, NN5 hoặc CHUNG_VUNG nếu AUC vùng này cao hơn NB chọn biến **và** đạt quy tắc của `report/28` (Log Loss 5 fold, Log Loss 30 ngày, Macro-F1 5 fold không xấu hơn). Không bản nào đạt thì dừng, không mở phần 30%.

**Phần B. Chỉ kết luận khi đủ chắc chắn**

Mô hình trả lời khi |p − 0,5| vượt một mức, còn lại ghi "chưa chắc". Mức này lấy từ phân vị của |p − 0,5|, **không dùng nhãn**, với hai mục tiêu: trả lời 80% và 50% số bài.

- Chia ngẫu nhiên: mức lấy từ dự đoán 5 fold của phần phát triển, áp lên 30% để riêng.
- Học lại mỗi 30 ngày: mức của mỗi kỳ lấy từ dự đoán các kỳ trước của phần phát triển; kỳ đầu không có quá khứ nên bỏ.

Mô hình chính là NB chọn biến; C0 và TB_3 để tham khảo. Cơ chế được coi là dùng được nếu, ở cả hai cách chấm và cả hai mục tiêu: tỷ lệ trả lời thực tế lệch mục tiêu không quá 5 điểm phần trăm, và tỷ lệ đúng trên bài được trả lời cao hơn tỷ lệ đúng trên mọi bài với khoảng tin cậy bootstrap 95% của hiệu nằm trên 0. Kết quả 5 fold của phần phát triển đã được xem trước khi viết kế hoạch này. Dự đoán trên 30% là các dự đoán đã có từ `report/28`.
