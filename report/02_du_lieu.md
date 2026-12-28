# Nguồn dữ liệu, làm sạch và gán nhãn

## 1. Nguồn dữ liệu

Nghiên cứu dùng tập Online News Popularity của UCI Machine Learning Repository [9], do Fernandes và cộng sự công bố kèm bài báo năm 2015 [1]. Mỗi bản ghi mô tả một bài viết trên trang Mashable bằng các đặc trưng thống kê; nội dung bài viết không có trong dữ liệu. Theo tệp mô tả, dữ liệu được thu thập ngày 08/01/2015.

Tệp mô tả ghi 39.797 bản ghi, còn tệp CSV có 39.644 bản ghi. Chưa xác định được nguyên nhân chênh lệch; mọi số liệu trong báo cáo tính từ tệp CSV. Tệp có 61 cột: 58 đặc trưng dự đoán, hai cột không dùng để dự đoán (`url`, `timedelta`) và cột mục tiêu `shares`. Không có ô thiếu, không có dòng trùng hoàn toàn và không có địa chỉ bài viết nào lặp lại.

## 2. Làm sạch

Ba biến tỷ lệ `n_unique_tokens`, `n_non_stop_words`, `n_non_stop_unique_tokens` phải nằm trong đoạn [0, 1]. Một bản ghi (chỉ số dòng 31037, đếm từ 0) vi phạm ở cả ba biến, với các giá trị 701, 1.042 và 650, nên bị loại. Còn lại 39.643 bản ghi. Quy tắc dựa trên định nghĩa của biến, không ước lượng từ dữ liệu, nên áp dụng trước khi chia tập không gây rò rỉ thông tin.

Ba biến từ khóa có giá trị âm (Bảng 1) dù về ý nghĩa là lượt chia sẻ. Tệp mô tả không giải thích các giá trị này. Nghiên cứu giữ nguyên chúng ở bộ đặc trưng gốc và không áp dụng phép biến đổi Log1p cho ba biến này.

**Bảng 1. Giá trị âm ở nhóm thống kê từ khóa**

| Biến | Số giá trị âm | Trong đó bằng -1 |
|---|---:|---:|
| `kw_min_min` | 22.980 | 22.980 |
| `kw_avg_min` | 833 | 694 |
| `kw_min_avg` | 6 | 6 |

## 3. Gán nhãn

Nhãn y = 1 (Popular) khi `shares` ≥ 1.400, ngược lại y = 0 (Unpopular). Ngưỡng lấy theo tệp mô tả của bộ dữ liệu. Sau làm sạch có 21.153 bài Popular (53,36%) và 18.490 bài Unpopular (46,64%).

Ma trận đặc trưng X gồm 58 cột. Ba cột bị loại khỏi X: `shares` vì trực tiếp sinh ra nhãn; `url` vì là định danh; `timedelta` vì phụ thuộc ngày thu thập dữ liệu, chỉ dùng để sắp xếp bài theo thời gian.

## 4. Thời điểm tính các biến về lượt chia sẻ của bài khác

Chín biến `kw_*` và ba biến `self_reference_*` được tính từ lượt chia sẻ của các bài khác. Tệp mô tả và trang UCI không nói các lượt chia sẻ đó được đo khi nào. Chúng tôi chưa đọc được toàn văn [1], nên chưa có câu trả lời từ tác giả.

Dữ liệu cho một phần câu trả lời với biến `kw_max_max` (lượt chia sẻ lớn nhất của từ khóa tốt nhất). Với mỗi ngày đăng (một giá trị `timedelta`), giá trị `kw_max_max` lớn nhất trong ngày được so với `shares` lớn nhất của các bài đăng trước ngày đó. Hai số bằng nhau ở cả 723 ngày so sánh được. Tuy nhiên, 723 ngày này không phải 723 bằng chứng độc lập: giá trị lớn nhất tích lũy chỉ có 11 mức, và 546 ngày cùng dựa vào một bài có 843.300 lượt chia sẻ. Bằng chứng chính nằm ở các mức và thời điểm chuyển mức (Bảng 2): mức nào cũng bằng đúng `shares` của một bài, và xuất hiện đúng một ngày sau khi bài đó được đăng.

**Bảng 2. Các mức của `kw_max_max` lớn nhất theo ngày** (`timedelta` giảm dần theo thời gian)

| Mức | `timedelta` của bài có `shares` bằng mức | `timedelta` khi mức bắt đầu xuất hiện | Số ngày |
|---:|---:|---:|---:|
| 17.100 | 731 | 730 | 2 |
| 28.000 | 729 | 728 | 2 |
| 37.400 | 727 | 726 | 3 |
| 39.400 | 724 | 723 | 2 |
| 51.900 | 722 | 721 | 14 |
| 69.100 | 708 | 707 | 22 |
| 80.400 | 686 | 685 | 7 |
| 227.300 | 679 | 678 | 2 |
| 617.900 | 677 | 676 | 44 |
| 690.400 | 633 | 632 | 79 |
| 843.300 | 554 | 553 | 546 |

Ở mức từng bài, cả 39.565 giá trị dương của `kw_max_max` đều không vượt `shares` lớn nhất của các bài đăng trước, và đều trùng `shares` của ít nhất một bài đăng trước. Các quan sát này phù hợp với cách hiểu: biến được tính từ các bài đăng trước bài đang xét, theo con số ghi trong cột `shares`.

Nếu `shares` là số tích lũy đến lúc thu thập dữ liệu, như cách hiểu của nghiên cứu này, thì `kw_max_max` có thể chứa lượt chia sẻ phát sinh sau khi bài đang xét được đăng. Khả năng này rõ nhất với bài đăng ngay sau bài được tham chiếu. Đây không phải là rò rỉ nhãn của chính bài đang xét, nhưng là lý do để không khẳng định mô hình dùng các biến này có thể dự báo trước xuất bản.

Với các biến khác, bằng chứng yếu hơn hoặc chưa có:

- `kw_min_min`, `kw_min_max` và `kw_max_min` đối chiếu được một phần. Số giá trị dương trùng `shares` của một bài đăng trước lần lượt là 16.585/16.585, 22.509/22.536 và 38.714/38.825. Nhiều bài có cùng số lượt chia sẻ, nên các giá trị nhỏ dễ trùng ngẫu nhiên.
- Năm biến `kw_*` còn lại là giá trị trung bình hoặc phần lớn không trùng `shares` của bài nào, nên phép đối chiếu này không áp dụng được.
- Ba biến `self_reference_*` chưa kiểm chứng được. CSV không ghi bài nào được dẫn, và có bài được dẫn nằm ngoài CSV: ví dụ, 173.800 và 95.900 xuất hiện ở `self_reference_max_shares` nhưng không phải `shares` của bài nào.

Thí nghiệm A2 loại cả 12 biến để đo mức độ phụ thuộc của mô hình vào nhóm này.

## 5. Từ điển dữ liệu

Bảng 3 liệt kê 61 cột theo thứ tự trong CSV. Giá trị nhỏ nhất và lớn nhất tính trên 39.644 bản ghi gốc, làm tròn bốn chữ số thập phân. Sau khi loại bản ghi 31037, giá trị lớn nhất của ba biến tỷ lệ không vượt quá 1, và giá trị nhỏ nhất của `LDA_00` đến `LDA_04` tăng từ 0 lên khoảng 0,0182, vì đó là bản ghi duy nhất có năm biến này bằng 0; khoảng giá trị của các cột khác không đổi. Kiểu được xác định theo giá trị thực có trong cột.

**Bảng 3. Từ điển dữ liệu**

| STT | Cột | Nhóm | Kiểu | Nhỏ nhất | Lớn nhất | Mô tả |
|---:|---|---|---|---:|---:|---|
| 0 | `url` | Không dùng để dự đoán | chuỗi | – | – | Địa chỉ của bài viết |
| 1 | `timedelta` | Không dùng để dự đoán | số nguyên | 8 | 731 | Số ngày từ lúc đăng bài đến lúc thu thập dữ liệu |
| 2 | `n_tokens_title` | Tiêu đề, nội dung, từ khóa | số nguyên | 2 | 23 | Số từ trong tiêu đề |
| 3 | `n_tokens_content` | Tiêu đề, nội dung, từ khóa | số nguyên | 0 | 8.474 | Số từ trong nội dung |
| 4 | `n_unique_tokens` | Tiêu đề, nội dung, từ khóa | số thực | 0 | 701 | Tỷ lệ từ khác nhau trong nội dung |
| 5 | `n_non_stop_words` | Tiêu đề, nội dung, từ khóa | số thực | 0 | 1.042 | Tỷ lệ từ không phải từ dừng trong nội dung |
| 6 | `n_non_stop_unique_tokens` | Tiêu đề, nội dung, từ khóa | số thực | 0 | 650 | Tỷ lệ từ khác nhau trong số từ không phải từ dừng |
| 7 | `num_hrefs` | Liên kết và đa phương tiện | số nguyên | 0 | 304 | Số liên kết |
| 8 | `num_self_hrefs` | Liên kết và đa phương tiện | số nguyên | 0 | 116 | Số liên kết tới bài khác của Mashable |
| 9 | `num_imgs` | Liên kết và đa phương tiện | số nguyên | 0 | 128 | Số hình ảnh |
| 10 | `num_videos` | Liên kết và đa phương tiện | số nguyên | 0 | 91 | Số video |
| 11 | `average_token_length` | Tiêu đề, nội dung, từ khóa | số thực | 0 | 8,0415 | Độ dài trung bình của từ trong nội dung |
| 12 | `num_keywords` | Tiêu đề, nội dung, từ khóa | số nguyên | 1 | 10 | Số từ khóa trong siêu dữ liệu |
| 13 | `data_channel_is_lifestyle` | Chủ đề | nhị phân | 0 | 1 | Bài thuộc chủ đề Đời sống |
| 14 | `data_channel_is_entertainment` | Chủ đề | nhị phân | 0 | 1 | Bài thuộc chủ đề Giải trí |
| 15 | `data_channel_is_bus` | Chủ đề | nhị phân | 0 | 1 | Bài thuộc chủ đề Kinh doanh |
| 16 | `data_channel_is_socmed` | Chủ đề | nhị phân | 0 | 1 | Bài thuộc chủ đề Mạng xã hội |
| 17 | `data_channel_is_tech` | Chủ đề | nhị phân | 0 | 1 | Bài thuộc chủ đề Công nghệ |
| 18 | `data_channel_is_world` | Chủ đề | nhị phân | 0 | 1 | Bài thuộc chủ đề Thế giới |
| 19 | `kw_min_min` | Thống kê từ khóa | số nguyên | -1 | 377 | Từ khóa kém nhất: lượt chia sẻ nhỏ nhất |
| 20 | `kw_max_min` | Thống kê từ khóa | số thực | 0 | 298.400 | Từ khóa kém nhất: lượt chia sẻ lớn nhất |
| 21 | `kw_avg_min` | Thống kê từ khóa | số thực | -1 | 42.827,8571 | Từ khóa kém nhất: lượt chia sẻ trung bình |
| 22 | `kw_min_max` | Thống kê từ khóa | số nguyên | 0 | 843.300 | Từ khóa tốt nhất: lượt chia sẻ nhỏ nhất |
| 23 | `kw_max_max` | Thống kê từ khóa | số nguyên | 0 | 843.300 | Từ khóa tốt nhất: lượt chia sẻ lớn nhất |
| 24 | `kw_avg_max` | Thống kê từ khóa | số thực | 0 | 843.300 | Từ khóa tốt nhất: lượt chia sẻ trung bình |
| 25 | `kw_min_avg` | Thống kê từ khóa | số thực | -1 | 3.613,0398 | Từ khóa trung bình: lượt chia sẻ nhỏ nhất |
| 26 | `kw_max_avg` | Thống kê từ khóa | số thực | 0 | 298.400 | Từ khóa trung bình: lượt chia sẻ lớn nhất |
| 27 | `kw_avg_avg` | Thống kê từ khóa | số thực | 0 | 43.567,6599 | Từ khóa trung bình: lượt chia sẻ trung bình |
| 28 | `self_reference_min_shares` | Thống kê bài tham chiếu | số thực | 0 | 843.300 | Lượt chia sẻ nhỏ nhất của các bài Mashable được dẫn |
| 29 | `self_reference_max_shares` | Thống kê bài tham chiếu | số thực | 0 | 843.300 | Lượt chia sẻ lớn nhất của các bài Mashable được dẫn |
| 30 | `self_reference_avg_sharess` | Thống kê bài tham chiếu | số thực | 0 | 843.300 | Lượt chia sẻ trung bình của các bài Mashable được dẫn |
| 31 | `weekday_is_monday` | Ngày đăng và cuối tuần | nhị phân | 0 | 1 | Đăng vào Thứ Hai |
| 32 | `weekday_is_tuesday` | Ngày đăng và cuối tuần | nhị phân | 0 | 1 | Đăng vào Thứ Ba |
| 33 | `weekday_is_wednesday` | Ngày đăng và cuối tuần | nhị phân | 0 | 1 | Đăng vào Thứ Tư |
| 34 | `weekday_is_thursday` | Ngày đăng và cuối tuần | nhị phân | 0 | 1 | Đăng vào Thứ Năm |
| 35 | `weekday_is_friday` | Ngày đăng và cuối tuần | nhị phân | 0 | 1 | Đăng vào Thứ Sáu |
| 36 | `weekday_is_saturday` | Ngày đăng và cuối tuần | nhị phân | 0 | 1 | Đăng vào Thứ Bảy |
| 37 | `weekday_is_sunday` | Ngày đăng và cuối tuần | nhị phân | 0 | 1 | Đăng vào Chủ nhật |
| 38 | `is_weekend` | Ngày đăng và cuối tuần | nhị phân | 0 | 1 | Đăng vào cuối tuần |
| 39 | `LDA_00` | LDA | số thực | 0 | 0,927 | Mức gần với chủ đề LDA số 0 |
| 40 | `LDA_01` | LDA | số thực | 0 | 0,9259 | Mức gần với chủ đề LDA số 1 |
| 41 | `LDA_02` | LDA | số thực | 0 | 0,92 | Mức gần với chủ đề LDA số 2 |
| 42 | `LDA_03` | LDA | số thực | 0 | 0,9265 | Mức gần với chủ đề LDA số 3 |
| 43 | `LDA_04` | LDA | số thực | 0 | 0,9272 | Mức gần với chủ đề LDA số 4 |
| 44 | `global_subjectivity` | Cảm xúc và tính chủ quan | số thực | 0 | 1 | Tính chủ quan của nội dung |
| 45 | `global_sentiment_polarity` | Cảm xúc và tính chủ quan | số thực | -0,3937 | 0,7278 | Sắc thái cảm xúc của nội dung (âm: tiêu cực) |
| 46 | `global_rate_positive_words` | Cảm xúc và tính chủ quan | số thực | 0 | 0,1555 | Tỷ lệ từ tích cực trong nội dung |
| 47 | `global_rate_negative_words` | Cảm xúc và tính chủ quan | số thực | 0 | 0,1849 | Tỷ lệ từ tiêu cực trong nội dung |
| 48 | `rate_positive_words` | Cảm xúc và tính chủ quan | số thực | 0 | 1 | Tỷ lệ từ tích cực trong số từ không trung tính |
| 49 | `rate_negative_words` | Cảm xúc và tính chủ quan | số thực | 0 | 1 | Tỷ lệ từ tiêu cực trong số từ không trung tính |
| 50 | `avg_positive_polarity` | Cảm xúc và tính chủ quan | số thực | 0 | 1 | Sắc thái trung bình của các từ tích cực |
| 51 | `min_positive_polarity` | Cảm xúc và tính chủ quan | số thực | 0 | 1 | Sắc thái nhỏ nhất của các từ tích cực |
| 52 | `max_positive_polarity` | Cảm xúc và tính chủ quan | số thực | 0 | 1 | Sắc thái lớn nhất của các từ tích cực |
| 53 | `avg_negative_polarity` | Cảm xúc và tính chủ quan | số thực | -1 | 0 | Sắc thái trung bình của các từ tiêu cực |
| 54 | `min_negative_polarity` | Cảm xúc và tính chủ quan | số thực | -1 | 0 | Sắc thái nhỏ nhất của các từ tiêu cực |
| 55 | `max_negative_polarity` | Cảm xúc và tính chủ quan | số thực | -1 | 0 | Sắc thái lớn nhất của các từ tiêu cực |
| 56 | `title_subjectivity` | Cảm xúc và tính chủ quan | số thực | 0 | 1 | Tính chủ quan của tiêu đề |
| 57 | `title_sentiment_polarity` | Cảm xúc và tính chủ quan | số thực | -1 | 1 | Sắc thái cảm xúc của tiêu đề |
| 58 | `abs_title_subjectivity` | Cảm xúc và tính chủ quan | số thực | 0 | 0,5 | Mức chủ quan tuyệt đối của tiêu đề |
| 59 | `abs_title_sentiment_polarity` | Cảm xúc và tính chủ quan | số thực | 0 | 1 | Độ lớn tuyệt đối của sắc thái cảm xúc tiêu đề |
| 60 | `shares` | Mục tiêu | số nguyên | 1 | 843.300 | Số lượt chia sẻ, dùng để tạo nhãn |

Nguồn số liệu: các bảng trong `results/du_lieu/`, sinh bằng `src/data.py`.
