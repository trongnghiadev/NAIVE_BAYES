# Khám phá dữ liệu

Mọi số liệu trong phần này tính trên 31.714 bài của tập huấn luyện, trừ các số ghi rõ là của toàn bộ 39.643 bài. Kết quả chỉ dùng để mô tả dữ liệu. Các tỷ lệ và tương quan dưới đây là quan hệ quan sát được, không cho biết quan hệ nhân quả.

## 1. Số lượt chia sẻ và ngưỡng phân lớp

![Phân bố số lượt chia sẻ](../results/eda/hist_shares.png)

**Hình 1. Phân bố số lượt chia sẻ trên tập huấn luyện (thang log).** Đuôi phải rất dài: trung vị là 1.400 nhưng trung bình là 3.357,47.

Ngưỡng 1.400 nằm sát vùng đông bài nhất và bằng đúng trung vị. Có 1.252 bài (3,9%) có đúng 1.400 lượt chia sẻ và được gán nhãn Popular. Vì vậy nhiều bài ở hai lớp có số lượt chia sẻ gần nhau, và một phần lỗi phân lớp quanh ngưỡng là khó tránh.

## 2. Đặc trưng theo lớp

![Boxplot của 12 đặc trưng](../results/eda/boxplot.png)

**Hình 2. Mười hai đặc trưng đại diện cho các nhóm biến số, theo lớp.** Râu kéo tới giá trị xa nhất trong 1,5 lần khoảng tứ phân vị; điểm ngoài râu không vẽ. Biến đếm và lượt chia sẻ dùng thang log(1 + x). Hai hộp của mọi đặc trưng đều chồng lên nhau nhiều.

Khác biệt thấy rõ hơn ở `kw_avg_avg`, `kw_max_avg`, `self_reference_avg_sharess`, `LDA_02` và `num_imgs` (tứ phân vị trên là 2 ảnh ở Unpopular, 7 ảnh ở Popular, dù trung vị cùng bằng 1). Không đặc trưng nào trong hình tự nó tách được hai lớp.

## 3. Tỷ lệ Popular theo chủ đề, ngày đăng và thời gian

![Tỷ lệ Popular theo chủ đề](../results/eda/popular_theo_chu_de.png)

**Hình 3. Tỷ lệ Popular theo chủ đề.** Tỷ lệ cao nhất ở Mạng xã hội (75,3%), thấp nhất ở Thế giới (38,5%).

![Tỷ lệ Popular theo ngày đăng](../results/eda/popular_theo_ngay.png)

**Hình 4. Tỷ lệ Popular theo ngày đăng.** Thứ Bảy (74,3%) và Chủ nhật (68,4%) cao hơn các ngày trong tuần (49,0%–54,6%).

![Tỷ lệ Popular theo tháng](../results/eda/popular_theo_thang.png)

**Hình 5. Tỷ lệ Popular theo tháng đăng.** Tỷ lệ dao động từ 43,8% (07/2013) đến 68,4% (03/2013), không đi theo một chiều.

Trục tung của Hình 3–5 không bắt đầu từ 0 để thấy được khoảng tin cậy 95% (phương pháp Wilson). Trên toàn bộ dữ liệu, tỷ lệ Popular là 54,7% ở phần bài cũ và 48,0% ở phần bài mới; trong tập huấn luyện, hai số tương ứng là 54,7% và 48,1%. Phân phối nhãn thay đổi theo thời gian, nên kết quả trên tập chia ngẫu nhiên không bảo đảm giữ được với bài đăng sau.

## 4. Tương quan và ràng buộc giữa các đặc trưng

![Ma trận tương quan](../results/eda/tuong_quan.png)

**Hình 6. Độ lớn tương quan Pearson giữa 58 đặc trưng, trước và sau khi chặn giá trị ở phân vị 1% và 99%.** Các khối tương quan cao vẫn còn sau khi chặn, nên không phải chỉ do vài giá trị cực lớn. Phép chặn này chỉ dùng cho hình, không thuộc tiền xử lý của mô hình.

Có 18 cặp biến với |r| > 0,7 (`results/eda/cap_tuong_quan.csv`). Bảng 1 liệt kê 5 cặp cao nhất.

**Bảng 1. Năm cặp đặc trưng có |r| lớn nhất**

| Cặp đặc trưng | r | r sau khi chặn | r trong Unpopular | r trong Popular |
|---|---:|---:|---:|---:|
| `kw_max_min`, `kw_avg_min` | 0,945 | 0,903 | 0,924 | 0,966 |
| `n_non_stop_words`, `average_token_length` | 0,943 | 0,946 | 0,938 | 0,947 |
| `n_unique_tokens`, `n_non_stop_unique_tokens` | 0,938 | 0,938 | 0,939 | 0,936 |
| `self_reference_max_shares`, `self_reference_avg_sharess` | 0,862 | 0,903 | 0,879 | 0,855 |
| `kw_min_min`, `kw_max_max` | -0,858 | -0,859 | -0,872 | -0,848 |

Naive Bayes giả định các đặc trưng độc lập trong từng lớp. Các tương quan này vẫn cao khi tính riêng từng lớp, nên giả định không đúng với dữ liệu. Ngược lại, tương quan thấp cũng không chứng minh được độc lập có điều kiện.

Ngoài tương quan, dữ liệu có các ràng buộc chính xác:

- Năm biến LDA có tổng bằng 1 (sai khác lớn nhất 1,6×10⁻¹²).
- Mỗi bài có đúng một ngày đăng, và `is_weekend` bằng tổng hai biến Thứ Bảy, Chủ nhật ở mọi bài.
- Mỗi bài thuộc nhiều nhất một chủ đề. Số bài không thuộc chủ đề nào là 6.134 trên toàn bộ dữ liệu, 4.880 trong tập huấn luyện.
- Số bài không có nội dung là 1.181 trên toàn bộ dữ liệu, 940 trong tập huấn luyện. Ở các bài này, các tỷ lệ tính trên nội dung được ghi là 0 dù thực chất không xác định.

## 5. Độ lệch phân phối

![Độ lệch theo lớp](../results/eda/do_lech.png)

**Hình 7. Độ lệch của 58 đặc trưng trong từng lớp.** Các biến lượt chia sẻ của từ khóa và bài tham chiếu lệch phải mạnh nhất.

Trên tập huấn luyện đã làm sạch, 44 trong 58 đặc trưng có độ lệch tuyệt đối lớn hơn 1. Tính riêng từng lớp, con số là 42 ở Unpopular và 44 ở Popular. Giả định của Gaussian Naive Bayes áp dụng cho phân phối trong từng lớp, nên hai số sau mới là số cần xét. Trong 58 đặc trưng có 14 biến nhị phân; độ lệch của biến nhị phân chỉ phản ánh tỷ lệ giá trị 1.

Nguồn số liệu: `results/eda/`, `results/du_lieu/thong_ke.csv`, `results/chia_du_lieu/thong_ke.csv`, sinh bằng `src/eda.py`, `src/data.py`, `src/split.py`.
