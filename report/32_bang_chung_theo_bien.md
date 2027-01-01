# Naive Bayes nói gì về bài phổ biến (khám phá)

Dùng NB chọn biến 27 biến học trên phần phát triển (22.199 bài). Tập kiểm tra không bị đụng tới. "Phổ biến" là từ 1.400 lượt chia sẻ; tính chung, 53,4% số bài đạt mức này.

## Tóm tắt

- **Dấu hiệu mạnh nhất là lịch sử của từ khóa và của bài được dẫn.** Nhóm một phần năm bài có từ khóa phổ biến nhất có 67% bài phổ biến, nhóm thấp nhất 40%.
- **Cuối tuần có lợi rõ:** 71% so với 51% ngày thường.
- **Kênh quan trọng:** Social Media 75%, Tech 64%, còn Entertainment chỉ 42%.
- **Các quan hệ này khá bền.** 24 trong 27 biến có nhóm lệch đủ rõ để xét; 18 biến giữ nguyên chiều ở cả bốn giai đoạn liên tiếp.
- Đây là **tương quan, không phải nguyên nhân**. Ít bài được đăng cuối tuần hơn, và bài đăng khi đó có thể khác loại.

![Nhóm phổ biến nhất và ít phổ biến nhất theo từng biến](../results/nghien_cuu_du_lieu/bang_chung.png)

## 1. Cách đọc

Với mỗi biến, Naive Bayes cộng vào log-odds một lượng bằng chứng. "Đóng góp" là độ lớn trung bình của lượng này sau hiệu chỉnh. Biến số được chia thành năm nhóm bằng nhau khi trình bày; mô hình dùng 20 khoảng.

| Biến | Đóng góp | Nhóm cao nhất | % phổ biến | Nhóm thấp nhất | % phổ biến | Cùng chiều |
|---|---:|---|---:|---|---:|---:|
| `kw_avg_avg` | 0,193 | 3.861 đến 43.570 | 67,1 | 0 đến 2.276 | 40,3 | 100% |
| `self_reference_avg_sharess` | 0,164 | 6.450 đến 843.300 | 64,9 | 687 đến 1.608 | 38,5 | 100% |
| `self_reference_min_shares` | 0,152 | 3.400 đến 843.300 | 66,6 | 447 đến 966 | 40,2 | 100% |
| `kw_min_avg` | 0,124 | 2.208 đến 3.613 | 67,3 | 0 đến 1.432 | 49,2 | 100% |
| `is_weekend` | 0,119 | 1 | 70,8 | 0 | 50,7 | 100% |
| `LDA_00` | 0,097 | 0,3671 đến 0,92 | 59,7 | 0,02893 đến 0,04035 | 47,7 | 100% |
| `LDA_04` | 0,095 | 0,5168 đến 0,9264 | 61,2 | 0,03346 đến 0,1477 | 47,5 | 100% |
| `tháng đăng` | 0,095 | 3 | 64,1 | 10 | 47,7 | 80% |
| `num_hrefs` | 0,091 | 16 đến 304 | 62,9 | 6 đến 8 | 48,6 | 100% |
| `global_subjectivity` | 0,090 | 0,5227 đến 1 | 60,1 | 0 đến 0,3802 | 45,3 | 94% |
| `data_channel_is_entertainment` | 0,084 | 0 | 55,9 | 1 | 41,5 | 100% |
| `data_channel_is_tech` | 0,082 | 1 | 64,4 | 0 | 50,9 | 100% |
| `kw_avg_min` | 0,074 | 390,8 đến 42.830 | 61,4 | -1 đến 124,2 | 46,1 | 100% |
| `rate_negative_words` | 0,071 | 0,1667 đến 0,2488 | 58,5 | 0,4127 đến 1 | 46,4 | 88% |
| `min_positive_polarity` | 0,070 | 0 | 59,2 | 0,0625 đến 0,08333 | 48,2 | 92% |
| `weekday_is_saturday` | 0,065 | 1 | 74,2 | 0 | 52,0 | 100% |
| `data_channel_is_socmed` | 0,065 | 1 | 75,0 | 0 | 52,0 | 100% |
| `n_unique_tokens` | 0,062 | 0 đến 0,453 | 60,5 | 0,5125 đến 0,5649 | 50,7 | 100% |
| `kw_max_max` | 0,044 | 0 đến 663.600 | 60,8 | 843.300 | 51,9 | 100% |
| `title_subjectivity` | 0,042 | 0,55 đến 1 | 57,0 | 0,3333 đến 0,5487 | 51,5 | 100% |
| `weekday_is_tuesday` | 0,031 | 0 | 54,3 | 1 | 49,1 | 100% |
| `kw_min_min` | 0,031 | 4 đến 318 | 54,1 | -1 đến 0 | 52,8 | – |
| `weekday_is_wednesday` | 0,030 | 0 | 54,4 | 1 | 48,9 | 100% |
| `weekday_is_thursday` | 0,023 | 0 | 54,0 | 1 | 50,6 | 75% |
| `num_videos` | 0,023 | 1 đến 74 | 54,4 | 0 | 52,8 | – |
| `abs_title_subjectivity` | 0,016 | 0,3333 đến 0,4778 | 56,2 | 0 đến 0,09848 | 51,7 | 75% |
| `weekday_is_friday` | 0,014 | 1 | 55,5 | 0 | 53,0 | – |

"Cùng chiều" là tỷ lệ số lần một nhóm lệch rõ (tỷ số khả dĩ lệch từ khoảng 10%) giữ nguyên chiều khi xét riêng từng giai đoạn. Dữ liệu chia thành bốn giai đoạn có số bài gần bằng nhau. Dấu "–" nghĩa là năm nhóm trình bày không lệch đủ rõ để xét.

## 2. Những điểm cần cẩn thận

- **Tháng đăng không chắc là mùa vụ.** Tập dữ liệu chỉ có khoảng hai năm, nên mỗi tháng xuất hiện nhiều nhất hai lần. Lợi thế của tháng 3 và tháng 4 rõ ở năm đầu và yếu hơn ở năm sau.
- **Từ khóa và bài được dẫn là nhóm nghi ngờ về thời điểm đo.** Nếu các số này được lấy sau khi đăng bài thì chúng không dùng được để dự đoán trước khi đăng. Bỏ nhóm này mọi mô hình kém hẳn (`report/29_ghep_bien.md` mục 7).
- **Thứ tự đóng góp không phải thứ tự quan trọng của đời thực.** Biến bị bỏ có thể chỉ vì trùng thông tin với biến được giữ. Ví dụ `is_weekend` và `weekday_is_saturday` cùng được giữ nên chia nhau phần bằng chứng của cuối tuần.

## 3. Gợi ý cho người viết tin, nếu quan hệ là thật

Trong các yếu tố tòa soạn kiểm soát được, dữ liệu gợi ý thử: đăng thêm bài vào cuối tuần, dẫn tới những bài cũ từng được chia sẻ nhiều, và dùng từ 16 liên kết trở lên. Muốn biết có tác dụng thật hay không thì phải thử nghiệm có đối chứng, không thể kết luận từ tập dữ liệu này.

## 4. Chạy lại

`docker compose run --rm lab python src/run_evidence.py`
