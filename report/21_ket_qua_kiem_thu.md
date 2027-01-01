# Kết quả trên tập kiểm thử

## 1. Quá trình chấm

Ba phần được chấm đúng một lần, theo thứ tự test ngẫu nhiên, T1, T2, sau khi đã gắn tag `khoa-cau-hinh`. Nhật ký `results/kiem_thu/nhat_ky_chay.jsonl` ghi ba sự kiện cho mỗi phần (bắt đầu, đã ghi dự đoán, xong), không có lỗi và không có lần chạy lại. Dự đoán của từng bài được ghi trước khi tính chỉ số.

| Phần | Bài được chấm | Bắt đầu (UTC, ngày 01/01/2027) |
|---|---:|---|
| Test ngẫu nhiên | 7.929 | 04:42:59 |
| T1 | 26.437 | 04:43:42 |
| T2 | 7.951 | 04:44:05 |

Không tham số nào được thay đổi sau khi xem kết quả. Phần hình và phần phân tích khám phá được chỉnh sau khi chấm, chỉ đọc dự đoán đã lưu.

## 2. Kết quả trên test ngẫu nhiên

**Bảng 1. Kiểm định chéo (CV) và tập kiểm thử.** Khoảng tin cậy (KTC) 95% lấy từ bootstrap theo bài.

| Mô hình | CV Log Loss | CV Macro-F1 | CV AUC | CV ECE | Test Log Loss | Test Accuracy | Test Macro-F1 (KTC 95%) | Test AUC | Test Brier | Học (giây) |
|---|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|
| M0 | – | 0,348 | – | – | – | 0,534 | 0,348 (0,343–0,352) | – | – | <0,01 |
| M0b | 0,691 | 0,348 | 0,500 | 0,000 | 0,691 | 0,534 | 0,348 (0,343–0,352) | 0,500 | 0,249 | <0,01 |
| M1 | 1,520 | 0,494 | 0,627 | 0,263 | 1,108 | 0,531 | 0,492 (0,480–0,502) | 0,626 | 0,317 | 0,04 |
| M1b | 2,300 | 0,588 | 0,672 | 0,323 | 1,854 | 0,596 | 0,589 (0,578–0,600) | 0,677 | 0,336 | 0,07 |
| M2 | 1,606 | 0,621 | 0,673 | 0,257 | 1,521 | 0,633 | 0,633 (0,623–0,643) | 0,680 | 0,294 | 0,09 |
| M3 | 1,368 | 0,618 | 0,682 | 0,267 | 1,336 | 0,624 | 0,623 (0,613–0,634) | 0,686 | 0,300 | 1,18 |
| M4 | 0,662 | 0,600 | 0,664 | 0,071 | 0,661 | 0,604 | 0,601 (0,590–0,611) | 0,664 | 0,234 | 1,20 |
| M5 | 0,767 | 0,632 | 0,678 | 0,152 | 0,761 | 0,638 | 0,634 (0,623–0,645) | 0,680 | 0,251 | 0,07 |
| M6 | 0,821 | 0,641 | 0,690 | 0,178 | 0,818 | 0,638 | 0,636 (0,625–0,646) | 0,690 | 0,260 | 0,09 |
| M7 | 0,642 | 0,618 | 0,680 | 0,031 | 0,644 | 0,628 | 0,618 (0,607–0,629) | 0,679 | 0,226 | 0,09 |
| M8 | 0,641 | 0,628 | 0,679 | 0,012 | 0,642 | 0,630 | 0,624 (0,614–0,635) | 0,677 | 0,226 | 0,11 |
| **M9 (mô hình cuối)** | 0,627 | 0,648 | 0,702 | 0,021 | 0,629 | 0,649 | 0,648 (0,637–0,658) | 0,699 | 0,220 | 0,10 |
| M9, ngưỡng 0,5 | 0,627 | 0,647 | 0,702 | 0,021 | 0,629 | 0,650 | 0,648 (0,637–0,658) | 0,699 | 0,220 | 0,11 |
| M10 | 0,635 | 0,641 | 0,690 | 0,022 | 0,634 | 0,638 | 0,636 (0,625–0,646) | 0,690 | 0,222 | 0,09 |
| M10b | 0,634 | 0,638 | 0,690 | 0,013 | 0,633 | 0,638 | 0,633 (0,622–0,643) | 0,690 | 0,222 | 0,09 |
| M10c | 0,636 | 0,639 | 0,690 | 0,012 | 0,633 | 0,637 | 0,634 (0,623–0,644) | 0,691 | 0,222 | 0,09 |
| M11 | 0,889 | 0,647 | 0,696 | 0,186 | 0,895 | 0,647 | 0,646 (0,635–0,657) | 0,692 | 0,263 | 0,64 |
| M12, Logistic Regression | 0,622 | 0,654 | 0,710 | 0,013 | 0,622 | 0,658 | 0,655 (0,644–0,666) | 0,712 | 0,216 | 2,63 |
| M13, Random Forest | 0,606 | 0,668 | 0,733 | 0,029 | 0,611 | 0,662 | 0,657 (0,647–0,668) | 0,725 | 0,211 | 6,66 |
| M6, 10 khoảng | 0,885 | 0,647 | 0,702 | 0,194 | 0,893 | 0,650 | 0,648 (0,637–0,658) | 0,699 | 0,264 | 0,11 |
| M7, 10 khoảng | 0,631 | 0,635 | 0,697 | 0,026 | 0,634 | 0,646 | 0,639 (0,628–0,650) | 0,696 | 0,222 | 0,11 |
| M10b, 10 khoảng | 0,626 | 0,643 | 0,702 | 0,011 | 0,628 | 0,650 | 0,644 (0,633–0,655) | 0,699 | 0,219 | 0,10 |
| M10c, 10 khoảng | 0,628 | 0,645 | 0,701 | 0,012 | 0,630 | 0,650 | 0,648 (0,637–0,658) | 0,699 | 0,220 | 0,10 |

Khi không ghi số khoảng, M6, M7, M8, M10, M10b và M10c dùng 3 khoảng. Bản 10 khoảng của M10 trùng với M9 ở ngưỡng 0,5 nên không có dòng riêng. Dòng M9 lấy CV từ nested CV. CV của M4, M7, M8 và bản 10 khoảng của M7 lạc quan vì tham số được chọn trên chính các fold đó. Thời gian học là một lần đo trên toàn tập huấn luyện, chỉ để tham khảo. M0 không cho xác suất.

Log Loss tính không chặn xác suất. Nếu chặn như scikit-learn, Log Loss trên test của M1, M1b và M2 là 0,995; 1,740 và 1,455.

**Kết quả CV dự báo tốt kết quả kiểm thử.** Macro-F1 chênh không quá 0,006 ở mọi mô hình, trừ M2 (cao hơn CV 0,012) và M13 (thấp hơn CV 0,010). Mô hình cuối M9 đạt Macro-F1 0,648, gần như bằng mức của nested CV.

**Mức chất lượng chung là thấp.** Trừ hai mốc M0 và M0b, AUC của các mô hình nằm trong khoảng 0,63–0,72, và M9 đoán đúng 64,9% số bài trong khi đoán lớp đa số đã đúng 53,4%. Random Forest cũng chỉ đạt AUC 0,725. Với các đặc trưng này, cả ba họ mô hình đã thử đều chỉ phân biệt được hai lớp ở mức vừa phải.

![Ma trận nhầm lẫn](../results/phan_tich/ma_tran_nham_lan.png)

**Hình 1. Ma trận nhầm lẫn.** M3 bỏ sót 46% số bài Popular; M9 cân bằng hơn giữa hai loại lỗi.

![ROC và Precision-Recall](../results/phan_tich/roc_precision_recall.png)

**Hình 2. Đường ROC và Precision-Recall.** Chấm tròn là điểm làm việc ở ngưỡng đã khóa. Đường Precision-Recall vẽ từ recall 1%.

## 3. Sáu cặp kiểm định

**Bảng 2. Hiệu là mô hình sau trừ mô hình trước.** KTC 95% không hiệu chỉnh cho nhiều phép so sánh.

| Cặp | Chỉ số | Trước | Sau | Hiệu | KTC 95% | p gốc | p Holm | Kết luận ở mức 0,05 |
|---|---|---:|---:|---:|---|---:|---:|---|
| M1b → M3 | Macro-F1 | 0,589 | 0,623 | +0,0342 | 0,0270 đến 0,0410 | 0,0001 | 0,0006 | M3 tốt hơn |
| M3 → M6 | Macro-F1 | 0,623 | 0,636 | +0,0125 | 0,0019 đến 0,0229 | 0,0281 | 0,0843 | Không bác bỏ |
| M6 → M11, 10 khoảng | Macro-F1 | 0,648 | 0,646 | −0,0018 | −0,0087 đến 0,0051 | 0,601 | 1 | Không bác bỏ |
| M6 → M7 | Log Loss | 0,818 | 0,644 | −0,1743 | −0,1891 đến −0,1583 | 0,0001 | 0,0006 | M7 tốt hơn |
| M7 → M10 | Log Loss | 0,644 | 0,634 | −0,0096 | −0,0123 đến −0,0068 | 0,0001 | 0,0006 | M10 tốt hơn |
| M9 ở ngưỡng 0,5 → M9 | Macro-F1 | 0,648 | 0,648 | −0,0001 | −0,0031 đến 0,0028 | 0,936 | 1 | Không bác bỏ |

p gốc 0,0001 là giá trị nhỏ nhất có thể với 10.000 lần hoán vị.

![Sáu cặp](../results/phan_tich/sau_cap.png)

**Hình 3. Hiệu của sáu cặp đã chỉ định.**

**Cặp M3 và M6.** Khoảng tin cậy không chứa 0 nhưng p sau Holm là 0,084. Hai kết quả này không mâu thuẫn, vì chúng trả lời hai câu hỏi khác nhau. Khoảng tin cậy chỉ xét riêng một cặp, nên phù hợp với p gốc 0,028 (dưới 0,05). Holm kiểm soát xác suất có ít nhất một kết luận sai trong cả sáu cặp, nên đòi bằng chứng mạnh hơn: p đứng thứ tư từ nhỏ đến lớn được nhân với 3. Quy tắc kết luận đã khóa là p Holm, do đó đề tài **không kết luận** M6 tốt hơn M3 trên tập kiểm thử.

"Không bác bỏ" nghĩa là chưa đủ bằng chứng về khác biệt, không phải là đã chứng minh hai mô hình bằng nhau.

## 4. So với Logistic Regression và Random Forest

**Bảng 3. Đối chứng trừ M9 (mô tả, không thuộc sáu kiểm định)**

| Đối chứng | Hiệu Macro-F1 | KTC 95% | Hiệu Log Loss | KTC 95% |
|---|---:|---|---:|---|
| M12, Logistic Regression | +0,0074 | −0,0028 đến 0,0175 | −0,0075 | −0,0130 đến −0,0023 |
| M13, Random Forest | +0,0098 | 0,0015 đến 0,0184 | −0,0184 | −0,0226 đến −0,0140 |

**Hai đối chứng tốt hơn mô hình cuối về Log Loss; về Macro-F1 chỉ Random Forest tốt hơn rõ.** Với Log Loss, khoảng tin cậy của cả hai hiệu đều không chứa 0. Với Macro-F1, chỉ khoảng của Random Forest không chứa 0; với Logistic Regression thì chưa rõ. Sau khi cải tiến, Naive Bayes đến gần nhưng không vượt hai mô hình này. Ưu điểm còn lại của M9 là học nhanh, khoảng 0,1 giây so với 2,6 và 6,7 giây trong một lần đo, và mỗi đặc trưng đóng góp một số hạng riêng vào điểm log.

## 5. Đóng góp của từng thành phần

**Bảng 4. Hiệu sau trừ trước trên test (mô tả)**

| Thay đổi | Macro-F1 | KTC 95% | Log Loss | KTC 95% |
|---|---:|---|---:|---|
| M1 → M1b: chuẩn hóa | +0,097 | 0,086 đến 0,109 | +0,746 | 0,688 đến 0,804 |
| M1b → M2: Log1p | +0,044 | 0,035 đến 0,053 | −0,333 | −0,474 đến −0,204 |
| M3 → M4: tối ưu `var_smoothing` | −0,023 | −0,033 đến −0,013 | −0,674 | −0,727 đến −0,626 |
| M5 → M6, 10 khoảng: chia đều theo tần suất thay vì độ rộng | +0,013 | 0,005 đến 0,022 | +0,132 | 0,115 đến 0,148 |
| M6: 3 → 10 khoảng | +0,012 | 0,005 đến 0,019 | +0,075 | 0,064 đến 0,086 |
| M7 → M8: chọn 30 biến | +0,007 | 0,002 đến 0,012 | −0,001 | −0,003 đến 0,000 |
| M6 → M10, 10 khoảng: Temperature Scaling | 0,000 | 0,000 đến 0,000 | −0,263 | −0,285 đến −0,243 |
| M10 → M10b: Platt thay Temperature | −0,003 | −0,008 đến 0,002 | −0,001 | −0,002 đến 0,000 |
| M10 → M10c: isotonic thay Temperature | −0,002 | −0,005 đến 0,001 | −0,001 | −0,002 đến 0,000 |

Macro-F1 và Log Loss thường không đi cùng nhau. Chuẩn hóa và tăng số khoảng giúp phân loại tốt hơn nhưng làm mô hình tự tin quá mức. Tối ưu `var_smoothing` thì ngược lại. Trong bảng này, chỉ Temperature Scaling giảm mạnh Log Loss mà không đổi nhãn nào.

![Reliability](../results/phan_tich/reliability.png)

**Hình 4. Xác suất dự đoán và tỷ lệ Popular thực tế.** Temperature Scaling đưa ECE của mô hình cuối từ 0,196 xuống 0,024.

## 6. Theo thời gian: T1 và T2

**Bảng 5. T1 (gộp năm cửa sổ) và T2.** KTC 95% từ bootstrap theo ngày đăng.

| Mô hình | T1 Macro-F1 | KTC 95% | T1 AUC | T1 Log Loss | T2 Macro-F1 | KTC 95% | T2 AUC | T2 Log Loss |
|---|---:|---|---:|---:|---:|---|---:|---:|
| M1 | 0,486 | 0,479–0,493 | 0,624 | 3,172 | 0,475 | 0,464–0,486 | 0,646 | 1,353 |
| M3 | 0,614 | 0,606–0,622 | 0,672 | 1,572 | 0,611 | 0,598–0,624 | 0,685 | 1,510 |
| M6 | 0,639 | 0,632–0,646 | 0,688 | 0,734 | 0,657 | 0,646–0,669 | 0,717 | 0,740 |
| M7 | 0,514 | 0,500–0,527 | 0,640 | 0,673 | 0,638 | 0,628–0,650 | 0,710 | 0,633 |
| M10 | 0,639 | 0,632–0,646 | 0,688 | 0,638 | 0,657 | 0,646–0,669 | 0,717 | 0,619 |
| M12 | 0,634 | 0,625–0,643 | 0,687 | 0,640 | 0,666 | 0,654–0,678 | 0,720 | 0,618 |
| **M9** | 0,645 | 0,638–0,651 | 0,695 | 0,632 | 0,661 | 0,649–0,673 | 0,726 | 0,612 |
| M9, học lại T (phụ) | 0,645 | 0,638–0,651 | 0,696 | 0,631 | 0,661 | 0,649–0,672 | 0,726 | 0,611 |
| M10, học lại T (phụ) | 0,639 | 0,632–0,646 | 0,688 | 0,636 | 0,657 | 0,646–0,669 | 0,717 | 0,618 |
| M7, α theo cỡ phần học (phụ) | 0,565 | 0,554–0,576 | 0,649 | 0,673 | 0,638 | 0,628–0,650 | 0,710 | 0,633 |

**T1.** M9 giữ được Macro-F1 0,645 so với 0,648 trên test ngẫu nhiên. M7 giảm mạnh còn 0,514, với độ lệch chuẩn 0,141 giữa các cửa sổ; nguyên nhân được xem ở phần phân tích.

M9 cao hơn Logistic Regression 0,0107 Macro-F1 (KTC 95%: 0,0044 đến 0,0177). Chênh lệch này chủ yếu đến từ cửa sổ đầu, khi phần học chỉ có 5.255 bài: M9 đạt 0,602, M12 đạt 0,501. **Từ cửa sổ thứ ba trở đi, M12 cao hơn M9** ở cả ba cửa sổ. Như vậy M9 chỉ có lợi thế ở hai cửa sổ đầu, không phải tốt hơn nói chung. So sánh theo từng cửa sổ là **khám phá**, làm sau khi xem kết quả; nó không nằm trong sáu cặp kiểm định và chưa hiệu chỉnh cho nhiều phép so sánh.

![T1](../results/phan_tich/t1_theo_cua_so.png)

**Hình 5. Macro-F1 của từng cửa sổ T1.**

**T2.** Mọi mô hình trừ M1 và M3 có Macro-F1 cao hơn trên test ngẫu nhiên. Điều này không có nghĩa là mô hình dự đoán bài tương lai tốt hơn: hai tập chấm gồm những bài khác nhau, và tỷ lệ Popular ở T2 là 48,0% so với 53,4%. Kết luận phù hợp là chưa thấy dấu hiệu suy giảm của M9 trên nhóm bài mới này. M9 và M12 chưa phân biệt được ở T2: hiệu M9 trừ M12 là −0,006 Macro-F1 (KTC 95%: −0,015 đến 0,004).

**Học lại T** trong phần học của mỗi giao thức chỉ làm Log Loss của M9 giảm 0,001 ở cả T1 và T2, nên việc dùng T đã khóa không làm thay đổi kết luận.

Ba giới hạn khi đọc T1 và T2:

- α, T và τ được chọn trên tập huấn luyện ngẫu nhiên, có cả bài mới.
- Trong 26.437 bài được chấm ở T1, 5.345 bài cũng thuộc tập kiểm thử ngẫu nhiên, nên T1 không độc lập với Bảng 1.
- Khoảng 80% số bài của T2 đã được dùng trong quá trình phát triển.

Nguồn số liệu: `results/kiem_thu/`, `results/phan_tich/`.
