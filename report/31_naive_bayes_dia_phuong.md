# Làm mượt, hàng xóm và Naive Bayes địa phương (khám phá)

Nối tiếp `report/30`. Mọi vòng thử chỉ dùng phần phát triển (70% tập huấn luyện).

## Tóm tắt

Bốn vòng thử, 19 mô hình và 6 tổ hợp. Nghiên cứu dừng theo quy tắc ở mục 6, khi hai vòng liên tiếp không cải thiện đủ. Kết quả chấm trên tập kiểm tra ở `report/33_cham_cai_tien.md`.

- **Có ích:** biến hàng xóm (bài giống bài này từng phổ biến không), Naive Bayes địa phương kết hợp với Naive Bayes chung, và nhân bằng chứng với tần suất được chọn.
- **Không giúp:** làm mượt giữa các khoảng. Cột giá trị chính xác mạnh khi đứng riêng nhưng gần như không thêm gì khi đã có các biến khác.
- **Cần cẩn thận:** Naive Bayes địa phương đứng một mình kém đi theo thời gian.

| Mã | Log Loss, 5 fold | Macro-F1, 5 fold | Log Loss, học lại mỗi 30 ngày |
|---|---:|---:|---:|
| SEL20_LICH_BO (mốc) | 0,6143 | 0,6643 | 0,6176 |
| MUOT40 | 0,6176 | 0,6587 | 0,6201 |
| MUOT100 | 0,6195 | 0,6570 | 0,6210 |
| GT10 | 0,6138 | 0,6610 | 0,6185 |
| GT30 | 0,6132 | 0,6646 | 0,6180 |
| DP500 | 0,6113 | 0,6623 | 0,6226 |
| DP2000 | 0,6113 | 0,6634 | 0,6240 |
| DP2000_C | 0,6086 | 0,6667 | 0,6171 |
| HX | 0,6112 | 0,6646 | 0,6153 |
| HX_MUOT | 0,6117 | 0,6610 | 0,6151 |
| GT_HX | 0,6106 | 0,6668 | 0,6163 |
| GT_HX_DP | 0,6059 | 0,6686 | 0,6150 |
| TS_HX | 0,6093 | 0,6650 | 0,6137 |
| TS_GT_HX | 0,6088 | 0,6675 | 0,6130 |
| TS_HX_HB | 0,6080 | 0,6691 | 0,6131 |
| TS_J40_HX | 0,6082 | 0,6665 | 0,6131 |
| TB_NB | 0,6067 | 0,6684 | 0,6117 |
| TB_NB2 | 0,6059 | 0,6681 | 0,6111 |
| TB_3 (mốc) | 0,5992 | 0,6712 | 0,6111 |
| TB_3M | 0,5988 | 0,6722 | 0,6088 |
| S8_GT | 0,6014 | 0,6691 | 0,6173 |
| S5_HX | 0,6003 | 0,6687 | 0,6158 |
| S8_HX | 0,5999 | 0,6723 | 0,6163 |
| S12_HX | 0,6022 | 0,6682 | 0,6129 |
| TB_HX | 0,5983 | 0,6723 | 0,6107 |
| TB_DP | 0,5990 | 0,6713 | 0,6095 |
| TB_HX_DP | 0,5980 | 0,6725 | 0,6089 |

Phương pháp gốc: Naive Bayes địa phương (Frank, Hall và Pfahringer, 2003), chọn biến tham lam cho Naive Bayes (Langley và Sage, 1994). Cách cài đặt ở đây có thay đổi, xem `src/local_nb.py` và `src/data_nb.py`.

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
