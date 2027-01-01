# Ghép biến và lượng dữ liệu (khám phá)

Nối tiếp `report/28`. Chỉ dùng tập huấn luyện; tập kiểm tra, T1, T2 và mô hình đã khóa không bị đụng tới.

## Tóm tắt

**Không có phương án nào được xác nhận là tốt hơn NB chọn biến 27 biến của `report/28`.** Bản phức tạp nhất, thêm 100 biến ghép và bốn số khoảng, tốt hơn chút ít nhưng không đạt tiêu chí đặt trước. Vì vậy bản đơn giản vẫn là đề xuất.

Phần về dữ liệu cho năm kết quả đáng dùng:

- **Chọn đúng biến đáng giá hơn có thêm bài.** NB chọn biến học 2.220 bài có Log Loss 0,625 và Macro-F1 0,652. Mô hình cuối (C0) học 22.199 bài có 0,627 và 0,646.
- **Naive Bayes thuần gần như đã bão hòa.** Từ 15.539 lên 22.199 bài, Log Loss của C0 và NB chọn biến không giảm nữa. Mô hình có trọng số và phụ thuộc một cha thì vẫn tiếp tục tốt lên.
- **Mô hình cũ đi chậm.** Để 150 ngày không học lại, Log Loss của NB chọn biến chỉ tăng từ 0,609 lên 0,613; đến 240 ngày mới tụt rõ (0,626).
- **Lợi ích của chọn biến không đến từ các biến nghi ngờ về thời điểm đo.** Bỏ 12 biến từ khóa và bài được dẫn, nó vẫn giảm Log Loss thêm 0,014 so với C0.
- **Không nên bỏ bài cũ.** Khi học lại mỗi 30 ngày, học mọi bài trước đó có Log Loss thấp hơn chỉ học 180 hoặc 365 ngày gần nhất.

![Đường học theo số bài](../results/nghien_cuu_du_lieu/duong_hoc.png)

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

## 5. Kết quả trên phần phát triển

| Mô hình | Log Loss, 5 fold | Macro-F1, 5 fold | Log Loss, học lại mỗi 30 ngày |
|---|---:|---:|---:|
| Mốc: NB chọn biến (SEL20_LICH_BO) | 0,6143 | 0,6643 | 0,6176 |
| G_K: bốn số khoảng | 0,6118 | 0,6647 | 0,6181 |
| G_J40 / G_J100: thêm biến ghép | 0,6128 / 0,6139 | 0,6627 / 0,6624 | 0,6167 / 0,6169 |
| G_JT / G_J8 / G_JH | 0,6132 / 0,6145 / 0,6125 | 0,6618 / 0,6601 / 0,6623 | 0,6157 / 0,6181 / 0,6164 |
| **G_KJ: bốn số khoảng và 100 biến ghép (được chọn)** | 0,6114 | 0,6658 | 0,6161 |
| GP_*: mỗi biến gốc chỉ dùng một lần, 5 bản | 0,6133–0,6160 | 0,6601–0,6635 | 0,6168–0,6200 |
| TS: nhân với tần suất được chọn | 0,6126 | 0,6656 | 0,6159 |
| TS_J40 / TS_HB | 0,6106 / 0,6121 | 0,6641 / 0,6634 | 0,6149 / 0,6159 |

Đã thử 15 bản. Khác biệt với mốc đều dưới 0,004 Log Loss, nên chọn bản tốt nhất trong số đó có phần may mắn.

Buộc mỗi biến gốc chỉ xuất hiện một lần không giúp: nghi ngờ nêu ở vòng 2 không phải nguyên nhân chính, lỗi lệch cột mới là nguyên nhân.

## 6. Kiểm chứng trên 30% để riêng

| Cách chấm | Chỉ số | NB chọn biến | G_KJ | Hiệu [95%] | p | p (Holm) |
|---|---|---:|---:|---|---:|---:|
| Chia ngẫu nhiên | Log Loss | 0,6108 | 0,6078 | −0,0030 [−0,0057; −0,0002] | 0,037 | 0,073 |
| | Macro-F1 | 0,6646 | 0,6734 | +0,0089 [+0,0026; +0,0152] | 0,006 | |
| Học lại mỗi 30 ngày | Log Loss | 0,6182 | 0,6160 | −0,0022 [−0,0059; +0,0013] | 0,184 | 0,184 |
| | Macro-F1 | 0,6567 | 0,6611 | +0,0044 [−0,0025; +0,0114] | 0,235 | |

G_KJ **không đạt**. Macro-F1 khi chia ngẫu nhiên tăng, nhưng không phải chỉ số quyết định và không được hiệu chỉnh cho nhiều kiểm định.

## 7. Lượng dữ liệu

Trung bình 3 lần lấy mẫu từ phần phát triển, chấm trên 30% để riêng. Đây là mô tả, không có kiểm định.

| Số bài để học | C0: Log Loss | C0: Macro-F1 | NB chọn biến: Log Loss | NB chọn biến: Macro-F1 | Có trọng số, phụ thuộc một cha (S8): Log Loss | S8: Macro-F1 |
|---:|---:|---:|---:|---:|---:|---:|
| 1.110 | 0,641 | 0,630 | 0,634 | 0,641 | 0,646 | 0,627 |
| 2.220 | 0,638 | 0,633 | 0,625 | 0,652 | 0,633 | 0,640 |
| 4.440 | 0,632 | 0,640 | 0,617 | 0,661 | 0,617 | 0,660 |
| 8.880 | 0,629 | 0,643 | 0,614 | 0,663 | 0,605 | 0,670 |
| 15.539 | 0,627 | 0,644 | 0,611 | 0,664 | 0,600 | 0,672 |
| 22.199 | 0,627 | 0,646 | 0,611 | 0,665 | 0,597 | 0,673 |

Dưới khoảng 4.000 bài, mô hình đơn giản tốt hơn. Trên mức đó, mô hình học nhiều tham số hơn mới có lợi.

**Học bài gần đây hay mọi bài cũ?** Chấm trên phần phát triển, từ kỳ thứ 14 trở đi:

| Phần học | Log Loss | Macro-F1 |
|---|---:|---:|
| Mọi bài trước đó | 0,6089 | 0,6707 |
| 365 ngày gần nhất | 0,6102 | 0,6662 |
| 180 ngày gần nhất | 0,6119 | 0,6695 |

Dữ liệu có trôi, nhưng ít bài hơn gây hại nhiều hơn phần lợi từ việc chỉ học bài mới.

**Mô hình cũ đi nhanh đến đâu?** (kế hoạch, ghi trước khi chạy) Chấm trên cùng các bài từ kỳ thứ 14 trở đi của phần phát triển. Mô hình chỉ học những bài đăng trước đó ít nhất 0, 30, 60, 90, 150 hoặc 240 ngày. So C0, NB chọn biến và TB_3. Đây là mô tả, không dùng để chọn mô hình.

Kết quả trên 8.415 bài:

| Học đến trước đó (ngày) | Log Loss: C0 | NB chọn biến | TB_3 | Macro-F1: C0 | NB chọn biến | TB_3 |
|---:|---:|---:|---:|---:|---:|---:|
| 0 | 0,615 | 0,609 | 0,596 | 0,668 | 0,671 | 0,681 |
| 30 | 0,616 | 0,610 | 0,599 | 0,665 | 0,666 | 0,678 |
| 60 | 0,617 | 0,612 | 0,604 | 0,665 | 0,667 | 0,675 |
| 90 | 0,618 | 0,612 | 0,606 | 0,665 | 0,670 | 0,671 |
| 150 | 0,621 | 0,613 | 0,608 | 0,661 | 0,667 | 0,669 |
| 240 | 0,628 | 0,626 | 0,612 | 0,643 | 0,643 | 0,672 |

- Trong 150 ngày đầu, Log Loss của C0 và NB chọn biến tăng chậm, khoảng 0,004–0,006. Đến 240 ngày thì tụt rõ: Macro-F1 của cả hai còn 0,643.
- NB chọn biến có Log Loss thấp hơn C0 ở mọi độ trễ. Ở phép chia 6 khối hai mô hình ngang nhau; khác biệt là 6 khối chấm cả giai đoạn đầu, khi có ít bài để học.
- Học lại mỗi quý là đủ với Naive Bayes thuần. TB_3 được lợi nhiều hơn nếu học lại mỗi tháng.
- Độ trễ lớn hơn cũng có nghĩa là ít bài để học hơn, nên bảng này gộp cả hai tác động.

**Lợi ích có chỉ đến từ các biến nghi ngờ về thời điểm đo không?** (kế hoạch, ghi trước khi chạy) Bỏ nhóm biến từ khóa và bài được dẫn theo đúng định nghĩa của `report/17`, rồi chạy lại C0, NB chọn biến và S8 trên phần phát triển. Đây là mô tả, không dùng để chọn mô hình.

| Mô hình | Log Loss 5 fold, đủ biến | Log Loss 5 fold, bỏ 12 biến | Macro-F1 5 fold, bỏ 12 biến | Log Loss 30 ngày, bỏ 12 biến | Log Loss 6 khối, bỏ 12 biến |
|---|---:|---:|---:|---:|---:|
| C0 | 0,629 | 0,651 | 0,613 | 0,650 | 0,651 |
| NB chọn biến | 0,614 | 0,637 | 0,633 | 0,643 | 0,657 |
| Có trọng số, phụ thuộc một cha (S8, không có thứ hạng gần đây) | | 0,628 | 0,645 | 0,638 | 0,648 |

- **Phần lợi của chọn biến không đến từ nhóm biến nghi ngờ.** Chọn biến giảm Log Loss 0,014–0,015 dù có hay không có nhóm này.
- Nhưng **chất lượng chung phụ thuộc nhiều vào nhóm này**: bỏ đi thì mọi mô hình kém hẳn. Nếu các biến này được đo sau khi đăng bài, kết quả thực tế sẽ gần với bảng trên hơn.
- Ở 6 khối, khi bỏ nhóm này NB chọn biến kém C0.

## 8. Đính chính cho `report/27`

Các bản dùng cặp biến ở `report/27` học trọng số trên các cột bị lệch giữa các fold trong. Chạy lại với mã đã sửa, trên cùng phần phát triển:

| Mô hình | Log Loss, 5 fold | Macro-F1, 5 fold |
|---|---:|---:|
| 20 khoảng, thứ hạng gần đây (K20_HB) | 0,6108 | 0,6629 |
| + 60 cặp, mã cũ, 5 khoảng (K20_P60_HB) | 0,6106 | 0,6629 |
| + 60 cặp, mã đã sửa, 6 khoảng (K20_P60) | 0,6087 | 0,6644 |
| 20 khoảng, phụ thuộc một cha, thứ hạng gần đây (K20_S8_HB) | 0,6006 | 0,6713 |
| + 60 cặp, mã đã sửa (S8_P60) | 0,6010 | 0,6718 |

Cặp biến có ích hơn `report/27` đã ghi, nhưng vẫn kém phụ thuộc một cha và không thêm gì khi đã có nó. Kết luận của `report/27` giữ nguyên. TB_3 không dùng cặp nên số liệu của nó không đổi. Các bản dùng cặp làm cha (CapCha) chưa được chạy lại.

## 9. Giới hạn

- 30% để riêng đã được mở ba lần. Mọi kết luận ở đây cần dữ liệu mới để xác nhận.
- Chưa phương án nào được chấm trên tập kiểm tra. Mô hình cuối của bài giữ nguyên.
- Đường học chỉ có 3 lần lấy mẫu mỗi mức, riêng mức 22.199 bài là toàn bộ phần phát triển.

## 10. Chạy lại

| Việc | Lệnh |
|---|---|
| Các bản ghép biến | `docker compose run --rm lab python src/run_research_data.py --chay G_K G_J40 G_J100 G_JT G_J8 G_JH G_KJ GP_K GP_J40 GP_J100 GP_JT GP_KJ TS TS_J40 TS_HB K20_P60 S8_P60` |
| Kiểm chứng | `docker compose run --rm lab python src/run_research_data.py --kiem-chung ghep` |
| Đường học, cửa sổ thời gian | `docker compose run --rm lab python src/run_research_data.py --luong-du-lieu` |
| Mô hình cũ đi nhanh đến đâu | `docker compose run --rm lab python src/run_research_data.py --do-tre` |
| Hình | `docker compose run --rm lab python src/run_research_data.py --ve-duong-hoc` |
