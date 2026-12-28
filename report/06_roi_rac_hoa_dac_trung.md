# Rời rạc hóa và các bộ đặc trưng

## 1. Rời rạc hóa biến số

Nhánh Categorical cần mỗi đặc trưng nhận một số hữu hạn giá trị. Biến số được chia khoảng theo hai cách: equal-width chia đều miền giá trị, equal-frequency chia theo phân vị để các khoảng có số bài gần bằng nhau. Mỗi cách thử 3, 5, 7 và 10 khoảng. Biến nhị phân giữ nguyên.

Khoảng thứ j là nửa đoạn [e_j, e_{j+1}), chứa biên trái; khoảng cuối chứa cả hai biên. Biên được học từ phần huấn luyện của từng fold. Giá trị kiểm định nằm ngoài miền đã học được đưa vào khoảng đầu hoặc khoảng cuối. Trên fold thứ nhất, kết quả trùng với `KBinsDiscretizer` của scikit-learn ở mọi ô, cho cả 8 cấu hình.

Khi một giá trị lặp lại nhiều, một số phân vị trùng nhau và các khoảng có độ rộng bằng 0 bị gộp. Số khoảng thực tế K_i vì vậy có thể nhỏ hơn số khoảng danh nghĩa. Mô hình dùng K_i thực tế, vì K_i nằm trong mẫu số của công thức làm trơn.

**Bảng 1. Số khoảng thực tế của 44 biến số trên fold thứ nhất**

| Cách chia | Số khoảng danh nghĩa | Số biến có K_i nhỏ hơn danh nghĩa | Số biến còn 1 khoảng | Tổng K_i | Số khoảng rỗng |
|---|---:|---:|---:|---:|---:|
| Equal-width | 3 | 0 | 0 | 132 | 1 |
| Equal-width | 5 | 0 | 0 | 220 | 6 |
| Equal-width | 7 | 0 | 0 | 308 | 17 |
| Equal-width | 10 | 0 | 0 | 440 | 34 |
| Equal-frequency | 3 | 9 | 2 | 121 | 0 |
| Equal-frequency | 5 | 12 | 1 | 193 | 0 |
| Equal-frequency | 7 | 20 | 1 | 257 | 0 |
| Equal-frequency | 10 | 21 | 1 | 355 | 0 |

Hai cách chia có nhược điểm khác nhau. Với equal-width 10 khoảng, 10 biến có trên 95% số bài dồn vào một khoảng do đuôi phân phối dài, và 34 khoảng không có bài nào. Với equal-frequency không có khoảng rỗng, nhưng biến có nhiều giá trị lặp chỉ còn vài khoảng.

Ở equal-frequency 10 khoảng, `n_non_stop_words` chỉ còn một khoảng. Khi K_i = 1, xác suất có điều kiện bằng 1 ở cả hai lớp, nên biến này không đóng góp thông tin; nó vẫn được giữ trong bộ đặc trưng gốc để số chiều không đổi. Hệ quả là dấu hiệu bài không có nội dung không còn được tách riêng: 940 bài này nằm chung khoảng đầu của các biến như `n_tokens_content` với những bài có nội dung ngắn.

## 2. Ba bộ đặc trưng

**Bảng 2. Số chiều của ba bộ đặc trưng**

| Bộ | Nội dung | Biến số | Biến nhị phân | Biến danh nghĩa | Số chiều |
|---|---|---:|---:|---:|---:|
| FS0 | Đặc trưng gốc | 44 | 14 | 0 | 58 |
| FS1 | FS0 thêm bốn biến cờ | 44 | 18 | 0 | 62 |
| FS2 | FS1 sau khi giảm biến trùng, gộp chủ đề và ngày đăng | 41 | 4 | 2 | 47 |

**FS1** thêm `has_content` (bài có nội dung) và ba cờ đánh dấu giá trị âm của `kw_min_min`, `kw_avg_min`, `kw_min_avg`. Giá trị gốc giữ nguyên, vì ý nghĩa của các giá trị âm chưa được xác minh. Trong tập huấn luyện, ba cờ này bằng 1 ở 18.315, 663 và 5 bài. Cờ cuối gần như hằng số.

**FS2** thay đổi FS1 như sau:

1. Bỏ `is_weekend`, vì biến này bằng tổng hai biến Thứ Bảy và Chủ nhật.
2. Trong mỗi cặp có |r| > 0,9 của bộ gốc, bỏ biến có trung bình |r| với các đặc trưng khác lớn hơn. Quy tắc không dùng nhãn. Ba biến bị bỏ là `n_non_stop_words`, `n_non_stop_unique_tokens` và `kw_avg_min`. Phần huấn luyện của cả 5 fold đều cho cùng danh sách này.
3. Gộp sáu biến chủ đề thành một biến có 7 nhóm (thêm nhóm "khác") và bảy biến ngày đăng thành một biến có 7 nhóm. Nhờ đó mô hình không nhân nhiều lần các xác suất của những biến loại trừ nhau.

FS2 vẫn còn một cặp có |r| > 0,9: `has_content` và `average_token_length` (0,943). Tương quan này do độ dài từ trung bình bằng 0 ở mọi bài không có nội dung. Cả hai biến được giữ lại vì `average_token_length` còn mang thông tin về các bài có nội dung.

Một hạn chế của FS1 là cờ của `kw_min_min` gần như trùng với khoảng đầu của chính biến này sau khi rời rạc hóa: trong tập huấn luyện chỉ có 63 bài mang giá trị từ 0 đến 3, còn lại mọi bài thuộc khoảng đó đều có giá trị −1. Naive Bayes sẽ tính thông tin này hai lần. Tương tự, `has_content` trùng với `n_non_stop_words` (r xấp xỉ 1), nên ở nhánh Gaussian thông tin này cũng bị tính hai lần. Tác động của FS1 và FS2 lên kết quả dự đoán được đánh giá ở thí nghiệm A1.

Nguồn số liệu: `results/dac_trung/`, sinh bằng `src/discretization.py` và `src/feature_sets.py`. Con số 63 bài lấy từ kiểm tra trong `tests/test_feature_sets.py`.
