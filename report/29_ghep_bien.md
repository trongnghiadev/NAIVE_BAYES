# Ghép biến và lượng dữ liệu (khám phá)

Nối tiếp `report/28`. Chỉ dùng tập huấn luyện; tập kiểm tra, T1, T2 và mô hình đã khóa không bị đụng tới.

## 1. Kế hoạch, ghi trước khi chạy

**Mốc:** NB chọn biến của `report/28` (SEL20_LICH_BO). Mọi phương án ở đây vẫn là Naive Bayes thuần: các biến được giữ có chung một hệ số 1/T.

**Ý tưởng**

| Mã | Kho ứng viên cho bước chọn |
|---|---|
| G_K | Mỗi biến có bốn bản: 5, 10, 20, 40 khoảng |
| G_J40, G_J100 | Thêm 40 hoặc 100 biến ghép từ các cặp tương tác mạnh nhất |
| G_JT | 40 cặp tương tác mạnh nhất và 40 cặp trùng thông tin nhất |
| G_J8 | Như G_J40 nhưng 8 khoảng mỗi biến |
| G_JH | G_J100 với thêm biến tỷ lệ và thứ hạng gần đây |
| G_KJ | Cả bốn số khoảng và 100 biến ghép |

Ghép hai biến nghĩa là coi cặp giá trị của chúng như một biến duy nhất, nên sự phụ thuộc giữa hai biến đó được mô hình hóa đúng. Mọi phương án có biến lịch và bỏ bài sát ngưỡng khi đếm, như mốc.

**Quy tắc chọn:** như `report/28`: Log Loss 5 fold thấp nhất trên phần phát triển, với điều kiện Log Loss khi học lại mỗi 30 ngày và Macro-F1 5 fold không xấu hơn mốc.

**Kiểm chứng:** 30% để riêng, chia ngẫu nhiên và học lại mỗi 30 ngày. Hai kiểm định Log Loss, hiệu chỉnh Holm, phải tốt hơn mốc ở cả hai. Phần này **đã được mở hai lần**, nên bằng chứng yếu hơn nữa.

**Câu hỏi về dữ liệu, không dùng để chọn mô hình**

1. Thêm bài thì có tốt hơn không? Học với 5% đến 100% phần phát triển, chấm trên 30% để riêng.
2. Chỉ học bài gần đây (180, 365 ngày) có tốt hơn học mọi bài cũ không, khi học lại mỗi 30 ngày?
