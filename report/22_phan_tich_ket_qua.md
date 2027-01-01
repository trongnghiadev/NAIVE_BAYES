# Phân tích lỗi, độ bền và trả lời câu hỏi nghiên cứu

Phần này mô tả mô hình cuối M9 trên tập kiểm thử. Các bảng theo nhóm đã được định trước khi chấm. Những phân tích nghĩ ra sau khi xem kết quả được ghi là **khám phá**: chúng không thuộc sáu cặp kiểm định, chưa hiệu chỉnh cho nhiều phép so sánh và chỉ dùng để gợi ý cách hiểu.

## 1. Lỗi theo nhóm

**Bảng 1. M9 theo chủ đề và ngày đăng**

| Nhóm | Số bài | Popular thật (%) | M9 đoán Popular (%) | Accuracy | Macro-F1 |
|---|---:|---:|---:|---:|---:|
| Thế giới | 1.629 | 38,6 | 10,4 | 0,649 | 0,525 |
| Công nghệ | 1.516 | 63,7 | 73,0 | 0,639 | 0,583 |
| Giải trí | 1.402 | 40,5 | 36,7 | 0,631 | 0,611 |
| Kinh doanh | 1.277 | 54,2 | 46,0 | 0,665 | 0,665 |
| Khác | 1.254 | 62,6 | 87,6 | 0,636 | 0,514 |
| Mạng xã hội | 438 | 77,6 | 86,8 | 0,781 | 0,626 |
| Đời sống | 413 | 60,8 | 85,2 | 0,596 | 0,487 |
| Thứ Hai đến thứ Sáu | 6.881 | 50,4 | 49,6 | 0,641 | 0,641 |
| Thứ Bảy | 510 | 75,3 | 80,0 | 0,741 | 0,627 |
| Chủ nhật | 538 | 69,9 | 71,9 | 0,660 | 0,588 |

![Lỗi theo nhóm](../results/phan_tich/loi_theo_nhom.png)

**Hình 1. Accuracy và tỷ lệ Popular theo nhóm.**

**Nhãn dự đoán phóng đại khác biệt giữa phần lớn chủ đề.** M9 đoán Popular ít hơn thực tế ở Thế giới, Giải trí và Kinh doanh, nhiều hơn thực tế ở bốn chủ đề còn lại. Nhận xét này nói về nhãn sau ngưỡng, không phải xác suất trung bình. Rõ nhất là Thế giới: 38,6% số bài là Popular nhưng M9 chỉ đoán 10,4%, nên tìm được 18% số bài Popular của chủ đề này. Accuracy 0,649 ở đây gây hiểu nhầm, vì đoán tất cả là Unpopular cũng đúng 61,4%.

Đoán lệch nhiều hơn tỷ lệ thật không tự nó là lỗi: một mô hình có xác suất đúng nhưng ít thông tin cũng dồn phần lớn bài về một phía của ngưỡng. Vì vậy cần xem cả xác suất trung bình.

**Bảng 2. Xác suất trung bình và recall của lớp Popular (khám phá)**

| Chủ đề | Popular thật | P trung bình, M9 | P trung bình, M12 | P trung bình, M13 | Recall M9 | Recall M12 | Recall M13 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Thế giới | 0,386 | 0,328 | 0,381 | 0,390 | 0,180 | 0,304 | 0,372 |
| Mạng xã hội | 0,776 | 0,652 | 0,752 | 0,698 | 0,918 | 0,979 | 0,944 |
| Giải trí | 0,405 | 0,458 | 0,413 | 0,438 | 0,498 | 0,380 | 0,460 |
| Công nghệ | 0,637 | 0,589 | 0,642 | 0,612 | 0,790 | 0,924 | 0,883 |

Ở Thế giới, M9 còn đánh giá thấp xác suất trung bình 0,058, trong khi Logistic Regression lệch dưới 0,006. Như vậy một phần lỗi là riêng của M9, không chỉ do đặc trưng thiếu thông tin. Chủ đề, từ khóa và các tỷ lệ LDA mang thông tin trùng nhau, và Naive Bayes cộng chúng như những bằng chứng độc lập; đây là cách giải thích hợp lý nhưng chưa được kiểm chứng riêng. Temperature Scaling dùng một T chung nên không sửa được sai lệch khác nhau giữa các chủ đề.

**Ngày đăng.** Accuracy cao vào thứ Bảy chủ yếu đi cùng tỷ lệ Popular cao: đoán tất cả là Popular đã đúng 75,3%, cao hơn M9 (74,1%). Macro-F1 cuối tuần thấp hơn ngày thường. Đây là quan hệ thống kê, không cho biết đăng bài vào cuối tuần có làm tăng lượt chia sẻ hay không.

## 2. Vùng sát ngưỡng phân lớp

Toàn bộ dữ liệu có 7.810 bài (19,7%) với 1.200–1.600 lượt chia sẻ; tập kiểm thử có 1.623 bài.

**Bảng 3. M9 trong và ngoài vùng**

| Vùng | Số bài | Accuracy | Macro-F1 | AUC | Log Loss |
|---|---:|---:|---:|---:|---:|
| 1.200–1.600 | 1.623 | 0,539 | 0,539 | 0,547 | 0,726 |
| Ngoài vùng | 6.306 | 0,677 | 0,676 | 0,736 | 0,604 |

Trong vùng này mô hình gần như đoán ngẫu nhiên, và Log Loss còn cao hơn mức 0,691 của M0b. Kết quả này là tự nhiên: nhãn được cắt ở 1.400, nên bài 1.300 và bài 1.500 lượt chia sẻ khác nhãn dù gần như không khác nhau. Logistic Regression và Random Forest cũng chỉ đạt Macro-F1 0,546 và 0,522. Bỏ vùng này ra, AUC vẫn chỉ 0,736, nên cách đặt ngưỡng nhãn chỉ giải thích một phần lỗi.

## 3. Các bài rất tự tin nhưng sai

**Bảng 4. Các bài có độ tin từ 0,8 trở lên**

| Mô hình | Số bài | Số bài sai | Tỷ lệ sai (%) | Độ tin trung bình |
|---|---:|---:|---:|---:|
| M3 | 5.808 | 1.985 | 34,2 | 0,959 |
| M9 | 594 | 87 | 14,6 | 0,837 |
| M12 | 769 | 120 | 15,6 | 0,853 |
| M13 | 618 | 74 | 12,0 | 0,842 |

M3 tin trung bình 95,9% nhưng sai hơn một phần ba. Ở M9, tỷ lệ sai 14,6% gần với mức 16,3% suy ra từ độ tin trung bình, nên nhóm này không còn dấu hiệu tự tin quá mức. Một số lỗi tự tin là điều phải có khi xác suất được hiệu chỉnh đúng.

Trong 87 lỗi này, 47 lỗi thuộc chủ đề Thế giới (khám phá). Ở 30 lỗi có độ tin cao nhất:

- 17 bài Popular bị đoán là Unpopular: 13 bài Thế giới và 4 bài Giải trí.
- 13 bài Unpopular bị đoán là Popular, phần lớn thuộc Đời sống và Công nghệ. Bài có độ tin cao nhất (0,938) là bài Công nghệ đăng thứ Bảy, chỉ có 916 lượt chia sẻ.
- 11 bài có 1.200–1.600 lượt chia sẻ, tức sát ngưỡng nhãn.

## 4. Độ bền

**Bảng 5. Macro-F1 trong bốn điều kiện, trong ngoặc là thứ hạng của sáu mô hình**

| Mô hình | CV | T1 | T2 | CV, bỏ 12 biến (A2) |
|---|---:|---:|---:|---:|
| M1 | 0,494 (6) | 0,486 (6) | 0,475 (6) | 0,591 (5) |
| M3 | 0,618 (4) | 0,614 (4) | 0,611 (5) | 0,591 (4) |
| M6, M10 | 0,641 (2) | 0,639 (1) | 0,657 (2) | 0,610 (2) |
| M7 | 0,618 (5) | 0,514 (5) | 0,638 (4) | 0,571 (6) |
| M12 | 0,654 (1) | 0,634 (3) | 0,666 (1) | 0,633 (1) |
| M9 (ngoài xếp hạng) | 0,648 | 0,645 | 0,661 | 0,614 |

Cột A2 của M9 dùng ngưỡng 0,5. Mọi mô hình trong bảng đều đổi hạng ít nhất một lần, nhưng nhiều lần đổi hạng đến từ chênh lệch rất nhỏ: M3 và M7 ở CV chỉ chênh 0,0004, M1 và M3 ở A2 chênh 0,0002. Vì vậy **phải đọc độ lớn, không chỉ đọc thứ hạng**. Hai điểm đáng chú ý ở T1 là M7 mất 0,104 dù vẫn xếp thứ 5, và M12 từ hạng 1 xuống hạng 3.

### M7 ở T1

**Bảng 6. Năm cửa sổ của T1 (tỷ lệ đoán Popular là phân tích khám phá)**

| Cửa sổ | Bài học | Popular lúc học (%) | Popular lúc chấm (%) | M7 đoán Popular (%) | M7, α theo cỡ: đoán Popular (%) | Macro-F1 M7 | Macro-F1 M7, α theo cỡ | Macro-F1 M9 | Macro-F1 M12 |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 5.255 | 60,6 | 52,2 | 100,0 | 99,5 | 0,343 | 0,349 | 0,602 | 0,501 |
| 2 | 10.583 | 56,4 | 48,6 | 98,9 | 82,5 | 0,347 | 0,523 | 0,652 | 0,632 |
| 3 | 15.864 | 53,8 | 55,3 | 82,7 | 71,2 | 0,557 | 0,613 | 0,632 | 0,642 |
| 4 | 21.094 | 54,2 | 58,3 | 72,3 | 66,2 | 0,621 | 0,636 | 0,648 | 0,664 |
| 5 | 26.402 | 55,0 | 53,2 | 71,9 | 68,8 | 0,616 | 0,630 | 0,671 | 0,684 |

α = 9.709 được chọn bằng kiểm định chéo 5 fold trên 31.714 bài, mỗi lần học khoảng 25.400 bài. Với 5.255 bài, mức làm trơn này lớn hơn cả dữ liệu, kéo các xác suất có điều kiện về gần phân phối đều, và kết quả gần như chỉ còn phụ thuộc tiên nghiệm: mô hình đoán mọi bài là Popular.

Giảm α theo cỡ phần học chỉ nâng Macro-F1 gộp từ 0,514 lên 0,565, vẫn thấp hơn M9 là 0,645. Cửa sổ 1 gần như không cải thiện. Vì vậy **cỡ α chỉ giải thích một phần**. Phần còn lại phù hợp với việc hai cửa sổ đầu có tỷ lệ Popular lúc học cao hơn lúc chấm khoảng 8 điểm phần trăm, nhưng thí nghiệm này chưa tách được nguyên nhân đó khỏi các thay đổi khác theo thời gian. Ở T2, phần học có 31.692 bài, α gần đúng cỡ và M7 hoạt động bình thường (0,638).

Kết quả này cho thấy một khác biệt thực tế giữa hai cách sửa độ tự tin. Temperature Scaling với T đã khóa giữ nguyên mọi nhãn ở ngưỡng 0,5 dù phần học lớn hay nhỏ, còn α lớn có thể làm hỏng cả nhãn.

### M9 và Logistic Regression ở T1

Khi gộp, M9 cao hơn M12 0,0107 Macro-F1 (KTC 95%: 0,0044 đến 0,0177). Tách theo cửa sổ thì kết luận khác đi.

**Bảng 7. Hiệu M9 trừ M12 (khám phá)**

| Cửa sổ | Macro-F1 | KTC 95% | Log Loss | KTC 95% |
|---|---:|---|---:|---|
| 1 | +0,101 | 0,084 đến 0,116 | −0,052 | −0,064 đến −0,041 |
| 2 | +0,020 | 0,006 đến 0,032 | −0,008 | −0,014 đến −0,002 |
| 3 | −0,010 | −0,024 đến 0,004 | +0,003 | −0,003 đến 0,010 |
| 4 | −0,016 | −0,026 đến −0,004 | +0,013 | 0,007 đến 0,018 |
| 5 | −0,013 | −0,024 đến −0,002 | +0,009 | 0,004 đến 0,015 |
| Gộp 2–5 | −0,004 | −0,010 đến 0,002 | +0,004 | 0,001 đến 0,007 |

Ưu thế khi gộp đến chủ yếu từ cửa sổ 1. Bỏ cửa sổ này, hiệu Macro-F1 đổi dấu nhưng khoảng tin cậy chứa 0, nên chưa phân biệt được hai mô hình; về Log Loss thì M12 tốt hơn. Kết luận được hỗ trợ là **M9 tốt hơn M12 ở hai cửa sổ đầu, không phải tốt hơn nói chung**. Ở hai cửa sổ này, phần học vừa nhỏ vừa có tỷ lệ Popular khác phần chấm, nên chưa tách được hai nguyên nhân.

### 12 biến nghi ngờ (A2)

Nếu 12 biến `kw_*` và `self_reference_*` không có sẵn trước khi đăng, mức chất lượng nên dùng là Macro-F1 0,614 và AUC 0,661, đo bằng CV. Nhóm chưa xác minh được thời điểm tính các biến này, nên không khẳng định mô hình dự báo được trước xuất bản.

## 5. Trả lời câu hỏi nghiên cứu

**Bảng 8. Tình trạng của các giả thuyết**

| Giả thuyết | Kết luận | Bằng chứng chính |
|---|---|---|
| H1a: Log1p hoặc Yeo-Johnson tốt hơn chỉ chuẩn hóa | Được ủng hộ | M1b → M3: +0,034 Macro-F1, p Holm 0,0006; M1b → M2: +0,044 (mô tả) |
| H1b: Categorical NB tốt hơn Gaussian NB | Chưa đủ bằng chứng | M3 → M6: +0,0125, p Holm 0,084 |
| H1c: Mixed NB không kém nhánh đơn tốt nhất | Chưa đủ bằng chứng | Hiệu −0,0018, KTC −0,0087 đến 0,0051; không có biên "không kém" đặt trước |
| H2: Miền log loại bỏ underflow, lợi ích tăng theo số đặc trưng và khi dùng float32 | Được ủng hộ | float32: M1 underflow 100% số bài, M3 4,1%; Log-Sum-Exp 0% |
| H3: Golden Section và Brent đạt Log Loss tương đương với ít lần gọi hơn | Được ủng hộ | 20–57 lần gọi so với hơn 1.000 của lưới đặc (gồm cả hàm mục tiêu của T) |
| H4a: Temperature Scaling giảm Log Loss ít nhất ngang tối ưu α, không đổi nhãn ở 0,5 | Được ủng hộ | M7 → M10: −0,0096, p Holm 0,0006; không nhãn nào đổi so với M6 |
| H4b: Ngưỡng tối ưu cải thiện Macro-F1 | Không được ủng hộ | −0,0001, KTC −0,0031 đến 0,0028, p 0,94 |

**RQ1. Biến đổi phân phối có ích; lợi ích của việc kết hợp hai nhánh chưa được chứng minh.** Yeo-Johnson cải thiện rõ so với chỉ chuẩn hóa. Log1p trên một phần số biến cho Macro-F1 cao hơn Yeo-Johnson 0,010 trên tập kiểm thử (khám phá), dù AUC thấp hơn, nên không thể nói biến đổi phức tạp hơn luôn tốt hơn. Categorical NB 3 khoảng cao hơn Gaussian NB, nhưng chưa đạt mức ý nghĩa sau Holm. Bản 10 khoảng có hiệu lớn hơn, +0,024 (KTC 95%: 0,014 đến 0,034), song cặp này không được chỉ định trước nên chỉ gợi ý một kiểm định cho nghiên cứu sau. Mixed NB không cho thấy lợi ích nào so với Categorical NB cùng số khoảng.

**RQ2. Miền log giúp phép tính ổn định, không giúp phân loại tốt hơn trong điều kiện thường.** Ở float64 với 58 đặc trưng, underflow chỉ gặp ở 0,16% số bài của M1. Lợi ích rõ ở float32 và khi có nhiều đặc trưng. Khi tích không bị underflow và không dưới chuẩn, tích trực tiếp còn chính xác hơn Log-Sum-Exp, dù cả hai sai số đều rất nhỏ.

**RQ3. Golden Section và Brent tìm cùng nghiệm với chi phí thấp hơn.** So với lưới đặc, số lần gọi giảm hàng chục lần. So với lưới nhiều tầng, mốc công bằng hơn, mức giảm chỉ là 1,6–2,8 lần. Với bài toán này, thời gian tiết kiệm so với lưới nhiều tầng ước tính dưới một giây. Cả hai phương pháp vẫn cần lưới khảo sát để phát hiện hàm nhiều cực trị và nghiệm suy biến.

**RQ4. Hiệu chỉnh cải thiện rõ chất lượng xác suất; tối ưu ngưỡng thì không.** Temperature Scaling đưa Log Loss của mô hình cuối từ 0,893 xuống 0,629 và ECE từ 0,196 xuống 0,024, không đổi nhãn nào ở ngưỡng 0,5. Ngưỡng tối ưu 0,508 quá gần 0,5 để tạo khác biệt: hai lớp gần cân bằng và xác suất đã được hiệu chỉnh.

**Trả lời chung.** Biến đổi và chia khoảng cải thiện **việc gán nhãn**, hiệu chỉnh cải thiện **chất lượng xác suất**, Log-Sum-Exp giữ **phép tính ổn định**. Tối ưu tham số làm trơn và ngưỡng không cải thiện việc gán nhãn. Mô hình cuối vẫn kém Random Forest ở cả hai chỉ số, và kém Logistic Regression ở Log Loss.

## 6. Giới hạn

- Mức phân biệt thấp (AUC 0,699). Xác suất của M9 sát thực tế khi tính chung toàn tập, nhưng theo từng chủ đề vẫn còn lệch. Mô hình không đủ tin cậy để quyết định từng bài.
- Các quan hệ ở đây là quan hệ dự đoán, không phải nhân quả.
- Kết quả thuộc một trang tin, giai đoạn 2013–2014, với ngưỡng 1.400 lượt chia sẻ.
- Khoảng tin cậy coi mô hình đã học là cố định, nên không gồm độ bất định do chọn tập huấn luyện khác.
- T1 và T2 không sạch hoàn toàn về thời gian: α, T và τ được chọn trên tập huấn luyện có cả bài mới.

Nguồn số liệu: `results/kiem_thu/`, `results/phan_tich/` (file khám phá có tiền tố `kham_pha_`), `results/on_dinh_so/`, `results/toi_uu/`, `results/bo_tro/`.
