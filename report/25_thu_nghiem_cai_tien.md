# Thử nghiệm hai cải tiến (khám phá)

Phần này làm sau khi đề tài đã chấm tập kiểm tra, nên **không thay đổi kết quả chính, mô hình cuối hay tag `v1.0`**. Mọi số ở đây chỉ dùng tập huấn luyện. Tập kiểm tra không được chấm lại.

## 1. Kế hoạch, ghi trước khi chạy

| Mã | Cấu hình |
|---|---|
| C0 | Categorical NB 10 khoảng + Temperature Scaling (mô hình cuối, ngưỡng 0,5) |
| C1 | C0, mỗi đặc trưng có trọng số riêng |
| C2 | C0, thêm từ trong tiêu đề |
| C3 | Cả hai |
| M12, M13 | Logistic Regression, Random Forest như trong đề tài |
| M12_TD, M13_TD | M12, M13 được thêm cùng điểm tiêu đề, để so sánh công bằng |

Cố định trước: làm trơn α = 1 cho từ, bỏ từ có ở dưới 5 bài học, mức phạt λ chọn trong 13 giá trị từ 10⁻⁵ đến 10 bằng fold trong.

Hai cách chấm: 5 fold đã khóa; và theo thời gian (bài train xếp theo ngày, sáu khối, học các khối trước để chấm khối sau). Cách thứ hai cần thiết vì từ trong tiêu đề có thể lỗi thời.

**Ba cặp chính:** C0 → C1, C0 → C2, C1 → C3. Một cải tiến được coi là **có triển vọng** khi đạt cả ba điều:

1. Log Loss giảm ở cả 5 fold.
2. Macro-F1 trung bình 5 fold không giảm.
3. Theo thời gian, Log Loss và Macro-F1 gộp đều không xấu đi.

Không có p-value: dự đoán của các fold dùng phần học chồng nhau, và ý tưởng có phần đến từ kết quả kiểm tra.
