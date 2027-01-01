# Dữ liệu và Naive Bayes thuần (khám phá)

Nối tiếp `report/27`. Chỉ dùng tập huấn luyện; tập kiểm tra, T1, T2 và mô hình đã khóa không bị đụng tới.

## Tóm tắt

**Naive Bayes thuần tốt lên rõ khi dùng ít biến hơn.** Mô hình chỉ giữ 27 biến được chọn từng bước, tất cả có cùng một hệ số, không học trọng số nào. Nó tốt hơn mô hình cuối và đạt tiêu chí đặt trước ở cả hai cách chấm.

Bảng dưới tính trên 30% tập huấn luyện để riêng.

| Cách chấm | Chỉ số | Mô hình cuối (C0) | NB chọn biến | TB_3 |
|---|---|---:|---:|---:|
| Chia ngẫu nhiên, 9.515 bài | Log Loss | 0,627 | 0,611 | 0,596 |
| | Macro-F1 | 0,646 | 0,665 | 0,676 |
| Học lại mỗi 30 ngày, 8.308 bài | Log Loss | 0,624 | 0,618 | 0,609 |
| | Macro-F1 | 0,653 | 0,657 | 0,664 |

- Trên cùng lần chia ngẫu nhiên, Logistic Regression có Log Loss 0,621 và Random Forest 0,605 (`report/27`). NB chọn biến đứng giữa hai mô hình này.
- Khi học lại mỗi 30 ngày, Log Loss giảm có ý nghĩa, còn Macro-F1 chưa khác rõ.
- TB_3 vẫn dự đoán tốt nhất, nhưng không còn là Naive Bayes thuần. NB chọn biến giữ được cách giải thích: mỗi biến cộng một lượng bằng chứng.
- Khoảng 19% số bài có 1.001–1.400 lượt chia sẻ, và ở đó mọi mô hình gần như đoán mò. Đây là giới hạn của cách đặt nhãn, không phải của riêng Naive Bayes.

![Độ khó theo lượt chia sẻ và đường chọn biến](../results/nghien_cuu_du_lieu/du_lieu_va_nb.png)

Ở hình phải, Log Loss tính trên chính các điểm dùng để chọn biến nên hơi lạc quan.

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

## 5. Điều học được từ dữ liệu

- **Bài gần ngưỡng rất khó đoán.** Với bài có 1.200–1.399 lượt chia sẻ, các mô hình đúng 44–48%. Với bài từ 5.000 lượt, con số là 76–79%.
- **Bốn biến từ khóa trôi rất mạnh:** kw_min_min, kw_max_max, kw_max_avg, kw_avg_max. Nửa cũ và nửa mới của dữ liệu có phân phối gần như khác hẳn (PSI từ 1,4 đến 8,0; trên 0,25 thường được coi là trôi mạnh). Chúng gần giống dấu thời gian. Bỏ chúng giúp khi để lâu không học lại (Log Loss 6 khối 0,635 → 0,630) nhưng kém đi ở hai cách chấm còn lại.
- **Tháng đăng bài có ích chút ít.** Tập huấn luyện chỉ trải hai năm, nên chưa biết đây là mùa vụ thật hay chỉ là đặc điểm của hai năm đó.

## 6. Kết quả trên phần phát triển

| Mô hình | Log Loss, 5 fold | Macro-F1, 5 fold | Log Loss, học lại mỗi 30 ngày |
|---|---:|---:|---:|
| **Nhánh thuần** | | | |
| C0: mô hình cuối | 0,6290 | 0,6468 | 0,6251 |
| Nhãn mềm, lớp con, tiêu đề, biến tỷ lệ | 0,6290–0,6353 | 0,6428–0,6470 | 0,6251–0,6321 |
| Phụ thuộc kênh | 0,6319 | 0,6392 | 0,6327 |
| Bỏ bài sát ngưỡng khi đếm | 0,6267 | 0,6497 | 0,6242 |
| Chọn biến, 10 khoảng | 0,6200 | 0,6540 | 0,6213 |
| Chọn biến, 20 khoảng | 0,6175 | 0,6581 | 0,6204 |
| + lịch | 0,6159 | 0,6609 | 0,6191 |
| + lịch, bỏ bài sát ngưỡng (**được chọn**) | 0,6143 | 0,6643 | 0,6176 |
| **Nhánh đầy đủ** | | | |
| TB_3 | 0,5992 | 0,6712 | 0,6111 |
| TB_3M: TB_3 với nhãn mềm (**được chọn**) | 0,5988 | 0,6722 | 0,6088 |

Đổi nhãn hay chia lớp con gần như không giúp Naive Bayes thuần. Phần lợi chính đến từ **chọn biến**: bỏ các biến trùng thông tin thì bằng chứng ít bị đếm lặp, và hệ số hiệu chỉnh T giảm từ khoảng 3,8 xuống 2,7, tức mô hình bớt tự tin quá mức ngay từ đầu.

## 7. Kiểm chứng

Hiệu là phương án mới trừ mốc. Log Loss âm là tốt hơn, Macro-F1 dương là tốt hơn. Holm chỉ áp cho bốn kiểm định Log Loss.

| Nhánh | Cách chấm | Hiệu Log Loss | p (Holm) | Hiệu Macro-F1 |
|---|---|---|---:|---|
| Thuần, so với C0 | Ngẫu nhiên | −0,0167 [−0,0206; −0,0129] | 0,0004 | +0,0188 [+0,0112; +0,0263] |
| | Học lại mỗi 30 ngày | −0,0056 [−0,0099; −0,0013] | 0,0099 | +0,0038 [−0,0041; +0,0116] |
| Đầy đủ, so với TB_3 | Ngẫu nhiên | −0,0009 [−0,0021; +0,0003] | 0,123 | −0,0002 [−0,0042; +0,0039] |
| | Học lại mỗi 30 ngày | −0,0018 [−0,0035; −0,0000] | 0,078 | +0,0028 [−0,0020; +0,0075] |

Nhánh thuần **đạt**. Nhánh đầy đủ **không đạt**: nhãn mềm không làm TB_3 tốt hơn đủ rõ.

**Chia lại 70/30 năm lần khác** (làm thêm sau khi kiểm chứng): Log Loss của NB chọn biến là 0,612–0,618, của C0 là 0,626–0,632, thấp hơn ở cả năm lần. Bỏ hai biến lịch thì vẫn tốt hơn C0 ở cả năm lần (0,614–0,620), nên phần lợi chính không đến từ tháng đăng bài. Các lần chia này dùng chung bài với phần phát triển nên không phải bằng chứng độc lập.

## 8. Các biến được giữ

Học trên phần phát triển, 27 biến được giữ theo thứ tự: `kw_avg_avg`, `self_reference_avg_sharess`, `is_weekend`, `data_channel_is_tech`, `tháng đăng`, `data_channel_is_socmed`, `LDA_00`, `n_unique_tokens`, `data_channel_is_entertainment`, `kw_min_avg`, `kw_avg_min`, `kw_min_min`, `title_subjectivity`, `min_positive_polarity`, `LDA_04`, `global_subjectivity`, `self_reference_min_shares`, `weekday_is_saturday`, `num_hrefs`, `weekday_is_friday`, `rate_negative_words`, `kw_max_max`, `weekday_is_tuesday`, `weekday_is_wednesday`, `num_videos`, `weekday_is_thursday`, `abs_title_subjectivity`.

Mỗi fold giữ 25–30 biến. 19 trong 27 biến được chọn ở cả 5 fold. Sau 11 biến đầu, Log Loss ngoài fold đã là 0,620, thấp hơn mô hình cuối dùng 58 biến.

Thứ tự chọn không phải thứ tự quan trọng. Khi hai biến trùng thông tin, biến nào được giữ có thể chỉ do chênh lệch nhỏ, ví dụ các biến LDA đổi giữa các fold.

## 9. Giới hạn

- 30% để riêng đã được mở một lần ở `report/27`, nên đây là bằng chứng yếu hơn một tập hoàn toàn mới.
- Chưa phương án nào được chấm trên tập kiểm tra. Mô hình cuối của bài giữ nguyên.
- Ở phép chia 6 khối, gồm cả giai đoạn đầu khi còn ít bài, NB chọn biến không hơn C0: Log Loss 0,635 ở cả hai. Độ trễ được đo riêng ở `report/29_ghep_bien.md` mục 7.
- Phép kiểm định hoán vị coi các bài là độc lập; khoảng tin cậy theo ngày ở cách chấm hằng tháng thận trọng hơn.

## 10. Chạy lại

| Việc | Lệnh |
|---|---|
| Mọi cấu hình | `docker compose run --rm lab python src/run_research_data.py --chay` |
| Biến được chọn, độ khó, hình | `docker compose run --rm lab python src/run_research_data.py --phan-tich` |
| Chia lại năm lần | `docker compose run --rm lab python src/run_research_data.py --chia-lai` |
| Kiểm chứng | `docker compose run --rm lab python src/run_research_data.py --kiem-chung` |

Mô hình ở `src/data_nb.py`, kiểm tra ở `tests/test_data_nb.py`, kết quả ở `results/nghien_cuu_du_lieu/`.
