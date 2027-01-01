# Dữ liệu và Naive Bayes thuần (khám phá)

Nối tiếp `report/27`. Chỉ dùng tập huấn luyện; tập kiểm tra, T1, T2 và mô hình đã khóa không bị đụng tới.

## 1. Kế hoạch, ghi trước khi chạy

**Điều đã thấy khi xem dữ liệu** (phần phát triển, 70%): các bài có 1.001–1.400 lượt chia sẻ gần như không phân biệt được; vài biến từ khóa đổi phân phối gần như hoàn toàn theo thời gian.

**Hai nhánh**

- **Nhánh thuần:** vẫn là Naive Bayes, chỉ có một hệ số hiệu chỉnh T. So với C0.
- **Nhánh đầy đủ:** được học trọng số. So với TB_3.

**Ý tưởng**

| Mã | Ý tưởng |
|---|---|
| BO | Bỏ các bài sát ngưỡng khi đếm tần suất; vẫn chấm trên mọi bài |
| MEM | Nhãn mềm: bài càng xa 1.400 lượt chia sẻ thì nhãn càng chắc |
| LOP | Chia mỗi lớp thành nhiều lớp con theo số lượt chia sẻ, rồi cộng xác suất |
| KENH | Mỗi biến phụ thuộc thêm vào kênh tin |
| BOTROI | Bỏ bốn biến từ khóa trôi mạnh nhất |
| DB | Thêm biến tỷ lệ: ảnh trên từ, liên kết nội bộ, từ khóa so với bài được dẫn |
| LICH, TD | Thêm tháng, ngày trong tháng; dấu hiệu đơn giản của tiêu đề |

Số lượt chia sẻ chỉ dùng của các bài trong phần học, không bao giờ là đầu vào lúc dự đoán.

**Cách chấm trên phần phát triển:** 5 fold; 6 khối thời gian; học lại mỗi 30 ngày.

**Quy tắc chọn, mỗi nhánh một phương án:** Log Loss 5 fold thấp nhất, với điều kiện Log Loss khi học lại mỗi 30 ngày và Macro-F1 5 fold không xấu hơn mốc của nhánh.

**Kiểm chứng:** chấm trên 30% để riêng, chia ngẫu nhiên và học lại mỗi 30 ngày. Phần này **đã được mở một lần** ở `report/27`, nên bằng chứng yếu hơn lần đầu. Bốn kiểm định Log Loss, hiệu chỉnh Holm; một nhánh đạt khi tốt hơn mốc ở cả hai cách chấm.
