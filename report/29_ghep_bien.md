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

## 2. Vòng 2, ghi trước khi chạy

Hai bản đầu (G_J40, G_J100) kém mốc. Nguyên nhân nghi ngờ: bước chọn giữ cả biến A lẫn cặp (A, B), hoặc hai bản số khoảng của cùng một biến, nên bằng chứng của A lại bị đếm lặp.

**Lỗi đã tìm thấy khi viết vòng 2.** Danh sách cặp được chọn lại ở từng fold trong, nên cột thứ q là cặp khác nhau ở các fold khác nhau. Bước chọn nhìn vào những cột bị trộn. Kết quả G_J40 và G_J100 ở trên vì vậy không dùng được, và các bản G_* được chạy lại sau khi sửa: cặp được chọn một lần trên cả phần học rồi giữ nguyên. Các bản dùng cặp trong `report/27` (P30, P100, K20_P*, CapCha) mắc cùng lỗi; S8_P60 và K20_P60 kiểm tra lại ý tưởng đó với mã đã sửa. TB_3 và SEL20_LICH_BO không dùng cặp nên không bị ảnh hưởng.

Vòng 2 buộc **mỗi biến gốc chỉ xuất hiện trong một cột được giữ**: khi thêm một cột, mọi cột đang giữ có chung biến gốc bị thay ra, và chỉ nhận bước đó nếu Log Loss vẫn giảm. Các bản: GP_K, GP_J40, GP_J100, GP_JT, GP_KJ. Quy tắc chọn giữ nguyên.

## 3. Vòng 3, ghi trước khi chạy

Chọn biến một lần dễ dao động: khi hai biến gần trùng nhau, chênh lệch nhỏ quyết định biến nào được giữ. Vòng 3 chọn biến 10 lần, mỗi lần trên một nửa số bài của phần học, rồi nhân bằng chứng của mỗi biến với **tần suất nó được chọn**. Sau đó vẫn chỉ có một hệ số T.

Các bản: TS (20 khoảng), TS_J40 (thêm 40 cặp tương tác), TS_HB (thêm thứ hạng gần đây). Trọng số ở đây là tần suất chọn, không tối ưu trực tiếp theo nhãn, nhưng mô hình không còn thuần như SEL20_LICH_BO và báo cáo phải nói rõ điều đó. Quy tắc chọn giữ nguyên, tính chung cho cả ba vòng.

## 4. Phương án được chọn, ghi trước khi kiểm chứng

Theo quy tắc ở mục 1, chọn **G_KJ**: Log Loss 5 fold 0,6114, Macro-F1 5 fold 0,6658, Log Loss khi học lại mỗi 30 ngày 0,6161; mốc là 0,6143, 0,6643 và 0,6176. TS_J40 có Log Loss thấp hơn (0,6106) nhưng Macro-F1 5 fold kém mốc nên bị loại. Chênh lệch nhỏ, nên có thể không được xác nhận.
