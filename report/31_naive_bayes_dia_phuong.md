# Làm mượt, hàng xóm và Naive Bayes địa phương (khám phá)

Nối tiếp `report/30`. Mọi vòng thử chỉ dùng phần phát triển (70% tập huấn luyện).

## 1. Luật chung cho các vòng từ đây, ghi trước khi chạy

- Phần 30% để riêng đã mở nhiều lần, nên **không dùng để xác nhận nữa**.
- Các vòng chỉ chọn trên phần phát triển, theo quy tắc của `report/28`: Log Loss 5 fold thấp nhất, với Log Loss khi học lại mỗi 30 ngày và Macro-F1 5 fold không xấu hơn mốc. Mốc là NB chọn biến (SEL20_LICH_BO).
- Khi dừng nghiên cứu, khóa tối đa ba phương án, push, rồi chấm **một lần duy nhất** trên tập kiểm tra 7.929 bài. Tập này chưa được dùng để thiết kế hay chọn phương án nào ở `report/25` đến nay. Kết quả được ghi là phân tích bổ sung; mô hình cuối đã khóa không thay đổi.

## 2. Vòng 1

| Mã | Ý tưởng |
|---|---|
| MUOT40, MUOT100 | 40 hoặc 100 khoảng, san số đếm giữa các khoảng kề nhau bằng nhân Gauss (độ rộng 1,5 và 3 khoảng), rồi chọn biến |
| HX, HX_MUOT | Thêm 12 biến: trong 50 hoặc 200 bài học giống nhất, bao nhiêu phần Popular và lượt chia sẻ trung bình (thang log) là bao nhiêu. "Giống" đo theo chủ đề, theo từ khóa, hoặc theo các biến còn lại. Biến mới đi vào Naive Bayes như biến thường |
| DP500, DP2000 | **Naive Bayes địa phương**: với mỗi bài cần đoán, học một Naive Bayes riêng từ 500 hoặc 2.000 bài giống nhất, bài càng xa trọng số càng nhỏ. Giả định độc lập chỉ cần đúng trong vùng lân cận |
| DP2000_C | Kết hợp DP2000 với NB chọn biến bằng hai hệ số |

Nhãn và lượt chia sẻ chỉ lấy từ bài trong phần học; một bài học không được tính là hàng xóm của chính nó.

## 3. Vòng 2, ghi trước khi chạy

Vòng 1 cho thấy làm mượt giữa các khoảng kề nhau làm kém đi. Điều đó gợi ý giá trị chính xác mang thông tin. Kiểm tra trên phần phát triển xác nhận ở vài biến từ khóa (`results/nghien_cuu_du_lieu/gia_tri_chinh_xac.csv`): chỉ cần biết giá trị chính xác của `kw_max_min`, AUC của riêng biến này tăng rõ. Các giá trị này lặp lại ở nhiều bài, nên có thể chúng đóng vai trò như mã nhận dạng của từ khóa.

| Mã | Ý tưởng |
|---|---|
| GT10, GT30 | Thêm cho mỗi biến số một cột coi **mỗi giá trị là một loại**, kéo về khoảng chứa nó bằng 10 hoặc 30 bài giả; rồi chọn biến |
| GT_HX | GT10 thêm các biến hàng xóm |
| GT_HX_DP | Tổ hợp GT_HX và DP2000 bằng hai hệ số |
| TS_GT_HX | GT_HX, mỗi cột nhân với tần suất được chọn |
| S8_GT | Bản có trọng số và phụ thuộc một cha, thêm cột giá trị; so với TB_3 |

Quy tắc chọn giữ nguyên.

## 4. Vòng 3, ghi trước khi chạy

Đưa hai ý tưởng có ích của vòng 1 vào nhánh có trọng số và phụ thuộc một cha; mốc là TB_3:

| Mã | Ý tưởng |
|---|---|
| S5_HX, S8_HX, S12_HX | Ba thành viên của TB_3, mỗi bản thêm 12 biến hàng xóm |
| TB_HX | Trung bình log-odds của ba bản trên |
| TB_DP | Trung bình của ba thành viên TB_3 và DP2000_C |
| TB_HX_DP | Trung bình của S5_HX, S8_HX, S12_HX và DP2000_C |

## 5. Vòng 4, ghi trước khi chạy

Khi viết kế hoạch này đã có kết quả của TS_GT_HX (Log Loss 5 fold 0,6088; 30 ngày 0,6130) và của tổ hợp HX với DP2000_C (0,6070; 0,6125), tính từ dự đoán đã lưu.

| Mã | Ý tưởng |
|---|---|
| TS_HX | Biến gốc và biến hàng xóm, nhân với tần suất được chọn: cột giá trị chính xác có cần thiết không? |
| TS_HX_HB | Thêm thứ hạng trong 60 ngày gần nhất |
| TS_J40_HX | Thêm 40 biến ghép |
| TB_NB | Trung bình log-odds của TS_GT_HX, DP2000_C và HX |
| TB_NB2 | Trung bình của TS_J40_HX, DP2000_C và TS_GT_HX |

## 6. Quy tắc dừng, ghi trước khi có kết quả vòng 3 và vòng 4

Dừng khi hai vòng liên tiếp không có phương án hợp lệ nào giảm Log Loss 5 fold thêm ít nhất 0,002 so với bản tốt nhất đã có của cùng nhánh. Mức phải đạt:

- Vòng 3, nhánh có trọng số: không quá 0,5968 (TB_3M là 0,5988).
- Vòng 4, nhánh chọn biến: không quá 0,6039 (GT_HX_DP là 0,6059).

Nếu cả hai vòng không đạt thì dừng, khóa tối đa ba phương án và chấm một lần trên tập kiểm tra.

## 7. Dừng và khóa, ghi trước khi chấm

Vòng 3 tốt nhất 0,5980 (cần 0,5968), vòng 4 tốt nhất 0,6059 (cần 0,6039): hai vòng liên tiếp không đạt nên dừng. Khóa phương án đứng đầu của ba nhánh theo quy tắc chọn:

| Mã | Tên gọi | Mô hình |
|---|---|---|
| SEL20_LICH_BO | NB chọn biến | Naive Bayes thuần, chọn biến từng bước, một hệ số T |
| GT_HX_DP | NB lân cận | Naive Bayes chọn biến có biến hàng xóm và cột giá trị chính xác, kết hợp với Naive Bayes địa phương bằng hai hệ số |
| TB_HX_DP | NB tổ hợp | Trung bình của ba Naive Bayes có trọng số, phụ thuộc một cha, có biến hàng xóm, và bản NB chọn biến kết hợp NB địa phương |

Cách chấm: học trên 31.714 bài huấn luyện, chấm 7.929 bài kiểm tra một lần bằng `src/run_final_improvement.py`. Tiêu chí: Log Loss thấp hơn mô hình cuối M9, hoán vị hai phía 9.999 lần, p sau Holm trên ba phương án dưới 0,05. So sánh với Logistic Regression (M12) và Random Forest (M13) là phụ, không hiệu chỉnh. Mức "chưa chắc" được khóa cùng lúc từ dự đoán trên phần phát triển. Kết quả nào cũng được báo cáo.
