# Nghiên cứu cải tiến (khám phá)

Ngày 01/01/2027. Chỉ dùng tập huấn luyện. Tập kiểm tra, T1, T2 và mô hình đã khóa không bị đụng tới.

## Tóm tắt

**Có một mô hình họ Naive Bayes tốt hơn rõ mô hình cuối, với điều kiện được học lại thường xuyên.** Tên là TB_3.

| Cách chấm | Chỉ số | Mô hình cuối (C0) | TB_3 | Random Forest | Gradient Boosting |
|---|---|---:|---:|---:|---:|
| Chia ngẫu nhiên, 9.515 bài để riêng | Log Loss | 0,627 | **0,596** | 0,605 | 0,598 |
| | Macro-F1 | 0,646 | **0,676** | 0,669 | 0,672 |
| Học bài cũ, chấm bài mới, 6 khối | Log Loss | 0,632 | 0,631 | 0,630 | 0,635 |
| | Macro-F1 | 0,641 | 0,639 | 0,637 | 0,637 |
| Học lại mỗi 30 ngày, 27.701 bài | Log Loss | 0,623 | **0,607** | 0,614 | 0,610 |
| | Macro-F1 | 0,656 | 0,665 | 0,659 | **0,666** |

- **Chia ngẫu nhiên:** tốt hơn C0 có ý nghĩa thống kê ở cả hai chỉ số.
- **Học bài cũ, chấm bài mới với 6 khối:** ngang C0. Vì vậy theo tiêu chí đặt trước, TB_3 **chưa được xác nhận**.
- **Học lại mỗi 30 ngày:** tốt hơn C0 ở 21/22 kỳ. Phép thử này nghĩ ra sau khi thấy kết quả trên, nên chỉ là khám phá.
- **Khuyến nghị:** giữ C0 làm mô hình cuối của bài. Nêu TB_3 là hướng phát triển; cần dữ liệu mới để xác nhận.

![Các bước cải tiến và kết quả khi học lại hằng tháng](../results/nghien_cuu/nghien_cuu.png)

Hình phải bỏ kỳ 22 vì chỉ có 114 bài; bảng vẫn tính kỳ này.

Gradient Boosting trong bảng được dùng cùng các biến thứ hạng như TB_3 (mã GBM_HB). Trong hình và báo cáo PDF, TB_3 viết là TB3.

**TB_3 khác mô hình cuối ở năm điểm**

1. Mỗi biến có trọng số riêng, thay cho một hệ số chung 1/T.
2. Chia 20 khoảng thay cho 10.
3. Cho mỗi biến phụ thuộc thêm một biến khác, không chỉ phụ thuộc lớp. Lần lượt từng biến làm "cha", rồi học trọng số cho từng cha.
4. Các biến từ khóa và bài được dẫn có thêm bản thứ hạng so với bài đăng 60 ngày trước, vì giá trị gốc của chúng trôi theo thời gian.
5. Lấy trung bình log-odds của ba mô hình như vậy.

Cái giá: TB_3 có phần học trọng số giống hồi quy logistic, nên không còn là Naive Bayes thuần và khó giải thích từng biến hơn.

## 1. Kế hoạch, ghi trước khi chạy

**Chống kết quả đẹp giả.** Thử nhiều ý tưởng trên cùng dữ liệu thì luôn có ý tưởng trông tốt do may mắn. Vì vậy 31.714 bài huấn luyện được tách một lần (seed 2027, phân tầng theo nhãn):

- **Phát triển, 70%:** thử mọi ý tưởng, chọn phương án.
- **Xác nhận, 30%:** chấm **một lần**, chỉ cho phương án đã chọn.

Các bài xác nhận từng có mặt trong các phép kiểm định chéo trước đây, nhưng chưa từng được dùng để so các mô hình mới dưới đây.

**Chấm trong phần phát triển:** 5 fold ngẫu nhiên; học bài cũ chấm bài mới với 6 khối và 10 khối.

**Ý tưởng vòng 1**

| Mã | Ý tưởng |
|---|---|
| C0, C1 | Mô hình cuối; bản có trọng số (`report/25`) |
| K5, K20, K40 | C1 với 5, 20, 40 khoảng |
| O10, O20 | Mỗi ô của mỗi biến có hệ số riêng, bị kéo về Naive Bayes |
| P30, P100 | C1 thêm 30 hoặc 100 cặp biến có tương tác mạnh nhất |
| TAN_T, TAN_W | Mỗi biến được phụ thuộc một biến khác (cây Chow-Liu), hiệu chỉnh bằng T hoặc có trọng số |
| AODE_T | Trung bình các mô hình một cha |
| TUOI180, TUOI365 | C1, bài cũ được tính nhẹ hơn |
| đuôi +EM | Ước lượng lại tỷ lệ Popular của lô bài mới, không dùng nhãn |
| M12, M13, GBM | Mốc so sánh: Logistic Regression, Random Forest, Gradient Boosting |

Các vòng sau kết hợp và tinh chỉnh ý tưởng tốt; mọi cấu hình đã thử đều được ghi lại trong `results/nghien_cuu/phat_trien.csv`.

**Quy tắc chọn.** Trong các mô hình họ Naive Bayes, lấy Log Loss 5 fold thấp nhất, với điều kiện so với C0: Macro-F1 5 fold không thấp hơn, và Log Loss gộp không cao hơn ở cả 6 khối lẫn 10 khối.

**Xác nhận.** So phương án được chọn với C0 trên phần xác nhận, mô hình chỉ học từ phần phát triển, theo hai cách: học toàn bộ phần phát triển; và học bài cũ chấm bài mới (6 khối). Mỗi cách xét Log Loss và Macro-F1: bốn kiểm định hoán vị, hiệu chỉnh Holm, mức 0,05. Gọi là **được xác nhận** khi Log Loss tốt hơn có ý nghĩa ở cả hai cách và Macro-F1 không kém có ý nghĩa ở cách nào.

## 2. Phương án được chọn, ghi trước khi mở phần xác nhận

Sau tám vòng, quy tắc chọn cho **TB_3**: trung bình log-odds của ba mô hình K20_S5_HB, K20_S8_HB và K20_S12. Chưa có con số nào trên phần xác nhận được tính.

Mốc tham khảo cũng được chấm ở phần xác nhận nhưng không kiểm định: TB_3+N50, C0+N50, C1, K20, K20_S8_HB, M12, M13, GBM, GBM_HB.

## 3. Câu hỏi bổ sung, ghi trước khi chạy

Phần xác nhận cho kết quả hai mặt: TB_3 tốt hơn hẳn khi chia ngẫu nhiên, nhưng chỉ ngang C0 khi học bài cũ chấm bài mới. Chia 6 khối nghĩa là mô hình không được cập nhật trong khoảng bốn tháng. Câu hỏi: **nếu học lại mỗi 30 ngày thì lợi thế có còn không?**

- Dùng cả 31.714 bài huấn luyện. Bỏ 90 ngày đầu để có bài học; sau đó cứ 30 ngày học lại bằng mọi bài cũ hơn và chấm 30 ngày kế tiếp.
- Hai mức trễ: 0 ngày, và 30 ngày (bài mới đăng chưa biết số chia sẻ cuối cùng nên chưa dùng để học).
- Mô hình: C0, TB_3, mốc M13 và GBM_HB. Ba cách đặt tỷ lệ nền: giữ nguyên, N50, G60.
- Xem hiệu gộp với C0 và khoảng tin cậy bootstrap theo ngày, cùng số kỳ tốt hơn.

Phần xác nhận đã mở nên đây là kết quả khám phá, không phải xác nhận.

## 4. Các phép thử độ bền, ghi trước khi chạy

1. **Tần suất học lại:** 30, 60, 120, 180 ngày, không trễ.
2. **Gỡ từng thành phần** khi học lại mỗi 30 ngày: C0, C1, K20, K20_S8, K20_S8_HB, TB_3.
3. **Chia lại 70/30 với năm hạt giống khác**, để biết kết quả chia ngẫu nhiên có phụ thuộc một lần chia hay không.
4. **Xáo nhãn phần học:** nếu không rò rỉ nhãn, AUC trên phần chấm phải gần 0,5.
5. **Xáo từng nhóm biến** của phần chấm: Log Loss tăng bao nhiêu thì mô hình dựa vào nhóm đó bấy nhiêu.

## 5. Kết quả các vòng phát triển

Đã thử 69 mô hình và 10 tổ hợp trung bình. Mỗi mô hình xét thêm cách giữ nguyên hoặc đổi tỷ lệ nền, tổng cộng 254 dòng trong `phat_trien.csv`. O20 và P100 có trong kế hoạch nhưng bị bỏ sót ở vòng 1, chỉ được chạy sau khi đã chấm phần xác nhận; có chúng hay không thì quy tắc vẫn chọn TB_3.

| Bước | Log Loss, 5 fold | Macro-F1, 5 fold | Log Loss, học lại mỗi 30 ngày |
|---|---:|---:|---:|
| C0: mô hình cuối | 0,6290 | 0,6468 | 0,6234 |
| C1: + trọng số riêng | 0,6156 | 0,6581 | 0,6180 |
| K20: + 20 khoảng | 0,6134 | 0,6602 | 0,6168 |
| K20_S8: + phụ thuộc một cha | 0,6041 | 0,6649 | 0,6114 |
| K20_S8_HB: + thứ hạng gần đây | 0,6006 | 0,6713 | 0,6111 |
| TB_3: trung bình ba mô hình | 0,5992 | 0,6712 | 0,6072 |

Hai bước lợi nhiều nhất là trọng số riêng và phụ thuộc một cha. Khi học lại hằng tháng, thứ hạng gần đây gần như không thêm gì.

**Những hướng không giúp**

- **Ước lượng tỷ lệ lớp bằng EM:** hỏng nặng, Log Loss theo thời gian có lúc trên 1,0. EM giả định P(x | lớp) không đổi, còn ở đây chính các biến từ khóa trôi.
- **Tỷ lệ Popular của 60 ngày gần nhất (G60):** tốt hơn chút khi chia ngẫu nhiên, xấu đi theo thời gian.
- **AODE nguyên bản và TAN:** tốt hơn C0 khi chia ngẫu nhiên, nhưng kém hẳn bản học trọng số cho từng cha.
- **Hệ số riêng cho từng ô, cặp biến làm cha, giảm trọng số bài cũ, mật độ bài đăng, tập hợp 24 mô hình:** không hơn phương án đơn giản hơn. Từ vòng 6, Log Loss 5 fold dừng ở khoảng 0,599.
- **Đính chính về cặp biến:** các bản P30, P100, K20_P* và cặp biến làm cha có lỗi chọn cặp khác nhau giữa các fold trong, nên bị đánh giá thấp. Chạy lại các bản cặp tương tác với mã đã sửa thì kết luận không đổi, xem `report/29_ghep_bien.md` mục 8.
- **Ghép TB với Gradient Boosting:** thấp nhất (0,598) nhưng không thuộc họ Naive Bayes nên không được chọn.

## 6. Kết quả phần xác nhận

Hiệu là TB_3 trừ C0. Log Loss âm là tốt hơn, Macro-F1 dương là tốt hơn.

| Cách chấm | Chỉ số | Hiệu | Khoảng tin cậy 95% | p (Holm) |
|---|---|---:|---|---:|
| Ngẫu nhiên | Log Loss | −0,0315 | [−0,0362; −0,0267] | 0,0004 |
| | Macro-F1 | +0,0304 | [+0,0222; +0,0388] | 0,0004 |
| Thời gian, 6 khối | Log Loss | −0,0008 | [−0,0066; +0,0052] | 1,0 |
| | Macro-F1 | −0,0023 | [−0,0118; +0,0072] | 1,0 |

Theo thời gian, TB_3 có Log Loss thấp hơn C0 ở bốn cửa sổ sau và cao hơn nhiều ở cửa sổ đầu (0,736 so với 0,678). Đó vẫn là giai đoạn tỷ lệ Popular tụt mạnh đã nêu ở `report/26`.

Lần chạy đầu của chương trình xác nhận dừng vì một lỗi cú pháp trước khi in ra số nào. Chỉ sửa câu lọc bảng, không đổi mô hình hay tiêu chí.

## 7. Kết quả khi học lại mỗi 30 ngày

Hiệu so với C0 (cùng độ trễ), khoảng tin cậy bootstrap theo ngày.

| Độ trễ | Mô hình | Log Loss | Hiệu Log Loss | Hiệu Macro-F1 | Số kỳ tốt hơn |
|---|---|---:|---|---|---:|
| 0 ngày | C0 | 0,6234 | | | |
| | TB_3 | 0,6072 | [−0,0192; −0,0131] | [+0,0039; +0,0133] | 21/22 |
| | Random Forest | 0,6145 | [−0,0114; −0,0064] | [−0,0027; +0,0073] | 18/22 |
| | Gradient Boosting | 0,6102 | [−0,0161; −0,0102] | [+0,0050; +0,0149] | 20/22 |
| 30 ngày | C0 | 0,6263 | | | |
| | TB_3 | 0,6159 | [−0,0136; −0,0072] | [+0,0001; +0,0097] | 20/22 |
| | TB_3, tỷ lệ nền 50% | 0,6142 | [−0,0149; −0,0092] | [+0,0034; +0,0137] | 20/22 |

Lợi thế của TB_3 giảm khi bài mới nhất chưa dùng được để học, nhưng vẫn còn. Kỳ 2 là kỳ duy nhất TB_3 kém C0 khi không trễ.

**Học lại thưa thì lợi thế nhỏ dần:**

| Học lại mỗi | C0 | TB_3 | Hiệu |
|---|---:|---:|---:|
| 30 ngày | 0,6234 | 0,6072 | −0,0161 |
| 60 ngày | 0,6240 | 0,6084 | −0,0156 |
| 120 ngày | 0,6269 | 0,6199 | −0,0070 |
| 180 ngày | 0,6322 | 0,6274 | −0,0048 |

## 8. Các phép thử độ bền

- **Chia lại năm lần:** TB_3 có Log Loss thấp hơn C0 (0,596–0,604 so với 0,626–0,632), Random Forest và Gradient Boosting ở cả năm lần. Các lần chia dùng chung bài với phần phát triển nên không phải bằng chứng độc lập.
- **Xáo nhãn phần học 56 lần:** AUC trung bình 0,503, sai số chuẩn 0,002, 29/56 lần trên 0,5. Không có dấu hiệu rò rỉ nhãn đáng kể. Ban đầu chỉ xáo 3 lần và cả ba đều hơi trên 0,5 (0,509–0,513), nên số lần được tăng lên 56 để kiểm tra kỹ hơn, với mô hình thành viên K20_S8_HB.
- **Chỉ trả lời khi mô hình chắc chắn** (phần xác nhận, chia ngẫu nhiên): với 20% bài chắc nhất, TB_3 đúng 85,2%, C0 đúng 79,5%. Với 50% bài, hai con số là 77,6% và 72,8%; với mọi bài, 67,9% và 64,8%.
- **Xáo từng nhóm biến:**

| Nhóm biến | Log Loss tăng | AUC giảm |
|---|---:|---:|
| Từ khóa (kw_*) | 0,049 | 0,070 |
| Kênh | 0,021 | 0,028 |
| Ngày trong tuần | 0,021 | 0,026 |
| Bài được dẫn (self_reference_*) | 0,018 | 0,024 |
| Độ dài, liên kết, ảnh, video | 0,014 | 0,017 |
| Chủ đề LDA | 0,010 | 0,012 |
| Cảm xúc và chủ quan | 0,005 | 0,006 |

TB_3 dựa nhiều nhất vào các biến từ khóa. Đây cũng là nhóm trôi theo thời gian và là nhóm đề tài nghi ngờ về thời điểm đo, nên lợi thế của TB_3 phụ thuộc vào việc các biến này thật sự có sẵn lúc đăng bài.

## 9. Giới hạn

- Phần xác nhận chỉ dùng được một lần và đã dùng. Mục 7 và 8 là khám phá.
- Phép thử hằng tháng dùng cả những bài từng tham gia chọn mô hình, nên có thể hơi lạc quan.
- Ngưỡng 1.400 là trung vị của toàn bộ dữ liệu, nên tỷ lệ nền 50% có dùng chút thông tin về toàn bộ giai đoạn.
- Gradient Boosting và Random Forest chạy với một cấu hình cố định, chưa được tinh chỉnh bằng công sức tương đương. Không nên kết luận Naive Bayes cải tiến tốt hơn hai họ mô hình này nói chung.

## 10. Chạy lại

67 mô hình ban đầu, phần xác nhận, phép thử hằng tháng và độ bền đã được chạy lại bằng bản mã cuối; các con số đều trùng khớp.

| Việc | Lệnh |
|---|---|
| Một số cấu hình | `docker compose run --rm lab python src/run_research.py --chay C0 C1 K20` |
| Bảng tổng hợp | `docker compose run --rm lab python src/run_research.py --bang` |
| Xác nhận | `docker compose run --rm lab python src/run_research_confirm.py` |
| Học lại hằng tháng | `docker compose run --rm lab python src/run_research_monthly.py` |
| Độ bền | `docker compose run --rm lab python src/run_research_robust.py` |
| Hình | `docker compose run --rm lab python src/plot_research.py` |

Kết quả nằm trong `results/nghien_cuu/`; mô hình trong `src/research_nb.py`; kiểm tra trong `tests/test_research_nb.py`.
Phương pháp gốc: AODE (Webb, Boughton và Wang, 2005), TAN (Friedman, Geiger và Goldszmidt, 1997), chỉnh tỷ lệ lớp bằng EM (Saerens, Latinne và Decaestecker, 2002).
