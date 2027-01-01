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

## 2. Vòng 2, ghi trước khi chạy

Vòng 1 cho thấy đổi nhãn và chia lớp con gần như không giúp nhánh thuần. Vòng 2 nhắm vào việc đếm lặp bằng chứng mà **không học trọng số**: chọn tập biến từng bước (Selective Naive Bayes). Bắt đầu từ tập rỗng, mỗi bước thêm biến làm Log Loss ngoài fold trong phần học giảm nhiều nhất, dừng khi không giảm thêm. Mọi biến được chọn có cùng hệ số 1/T, nên mô hình vẫn là Naive Bayes trên ít biến hơn.

Các bản: SEL (10 khoảng), SEL20 (20 khoảng), thêm BO35, LICH, DB và thứ hạng gần đây (HB); SELSP chọn trong các mô hình một cha; AODE với một hệ số T. Quy tắc chọn giữ nguyên.

## 3. Vòng 3, ghi trước khi chạy

Vòng 2 cho thấy chọn tập biến giúp nhiều. Vòng cuối chỉ ghép các ý đã có ích: chọn biến với đủ các biến mới (HB, DB, LICH) và bỏ bài sát ngưỡng khi đếm; chọn trong các mô hình một cha với cùng dữ liệu đó; và bản TB_3 dùng nhãn mềm. Sau vòng này áp quy tắc chọn rồi kiểm chứng.

## 4. Phương án được chọn, ghi trước khi kiểm chứng

- **Nhánh thuần: SEL20_LICH_BO.** Naive Bayes 20 khoảng trên tập biến chọn từng bước, thêm tháng và ngày trong tháng, bỏ bài sát ngưỡng khi đếm.
- **Nhánh đầy đủ: TB_3M.** Là TB_3 với ba mô hình thành viên đếm bằng nhãn mềm.

Trong vòng 3, phép chọn biến ở hai bản SELSP bị tràn số. Đã sửa điểm khởi đầu và chạy lại; các bản khác không đổi.
