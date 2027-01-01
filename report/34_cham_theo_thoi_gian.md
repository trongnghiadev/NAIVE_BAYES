# Chấm ba phương án cải tiến trên T1 và T2

Phân tích bổ sung. Ba phương án, mã mô hình và mức "chưa chắc" giữ đúng như đã khóa ở `report/31` mục 7; không sửa gì sau khi xem kết quả ở `report/33`.

## Tóm tắt

- **NB tổ hợp và NB lân cận đạt tiêu chí ở cả T1 và T2.** NB tổ hợp tốt nhất: Log Loss 0,618 ở T1 và 0,599 ở T2, so với 0,631 và 0,611 của mô hình cuối.
- **NB chọn biến chưa đạt tiêu chí** ở cả hai tập. Log Loss thấp hơn 0,003 và 0,004, nhưng khoảng tin cậy ở mức đặt trước vẫn chứa 0. Lợi ích nhỏ hơn trên bài ngẫu nhiên (0,011).
- **Khi có ít bài cũ thì cả ba đều kém mô hình cuối.** Ở cửa sổ đầu của T1, chỉ học từ 5.255 bài, mô hình cuối đơn giản hơn lại có Log Loss thấp nhất.
- So với Random Forest, NB tổ hợp có Log Loss thấp hơn ở cả hai tập; NB chọn biến thì ngang.

## 1. Kế hoạch, ghi trước khi chấm

**Cách chấm** giống `run_final.py`. T1: bài cũ chia sáu khối theo thời gian, học các khối trước rồi chấm khối kế tiếp (năm cửa sổ). T2: học toàn bộ bài cũ, chấm 7.951 bài mới nhất. Mỗi lần học lại từ đầu, kể cả chọn biến và hệ số T.

**Đối chứng chính:** mô hình cuối M9 học lại T trong từng cửa sổ (`M9_hoc_lai_T`), để hai bên cùng điều kiện. Đối chứng phụ: M9 đã khóa, Logistic Regression (M12), và Random Forest (M13, tham số đã khóa, lần đầu chấm trên T1 và T2).

**Tiêu chí:** Log Loss gộp thấp hơn đối chứng chính, với khoảng tin cậy bootstrap theo ngày đăng nằm hoàn toàn dưới 0. Có 3 phương án và 2 tập nên dùng mức 1 − 0,05/6 cho mỗi khoảng. Macro-F1 và các đối chứng khác chỉ báo cáo kèm khoảng 95%.

**Điều phải nói rõ:** T1 và T2 chia lại chính 39.643 bài, nên khoảng 80% bài của chúng nằm trong tập huấn luyện đã dùng để thiết kế ba phương án. Mô hình không học từ bài tương lai, nhưng việc *chọn* phương án đã nhìn thấy nhiều bài đó. Vì vậy kết quả ở đây yếu hơn một phép thử trên dữ liệu hoàn toàn mới. Để kiểm tra, mọi chỉ số được tính thêm riêng trên những bài thuộc tập kiểm tra ngẫu nhiên, là các bài chưa dùng khi phát triển.

Chấm một lần bằng `src/run_final_improvement_time.py`. Kết quả nào cũng được báo cáo.

## 2. Kết quả

T1 gộp 26.437 bài của năm cửa sổ; T2 có 7.951 bài. Mọi mô hình dùng ngưỡng 0,5, nên Macro-F1 của mô hình cuối lệch nhẹ so với báo cáo chính (ngưỡng 0,508).

| Mô hình | T1 Macro-F1 | T1 AUC | T1 Log Loss | T2 Macro-F1 | T2 AUC | T2 Log Loss |
|---|---:|---:|---:|---:|---:|---:|
| Mô hình cuối, học lại T | 0,644 | 0,696 | 0,631 | 0,663 | 0,726 | 0,611 |
| Logistic Regression | 0,634 | 0,687 | 0,640 | 0,666 | 0,720 | 0,618 |
| Random Forest | 0,639 | 0,705 | 0,625 | 0,673 | 0,737 | 0,607 |
| NB chọn biến | 0,649 | 0,703 | 0,628 | 0,668 | 0,730 | 0,607 |
| NB lân cận | 0,645 | 0,704 | 0,626 | 0,675 | 0,738 | 0,601 |
| NB tổ hợp | 0,651 | 0,715 | 0,618 | 0,679 | 0,742 | 0,599 |

**Kiểm định chính.** Log Loss trừ mô hình cuối học lại T; khoảng tin cậy ở mức 1 − 0,05/6. Cột Macro-F1 dùng khoảng 95%, không thuộc tiêu chí.

| Phương án | Tập | Hiệu Log Loss | Kết luận | Hiệu Macro-F1 |
|---|---|---|---|---|
| NB chọn biến | T1 | −0,0032 [−0,0070; 0,0007] | Chưa đạt | 0,005 [0,001; 0,010] |
| NB chọn biến | T2 | −0,0041 [−0,0088; 0,0004] | Chưa đạt | 0,005 [−0,003; 0,013] |
| NB lân cận | T1 | −0,0052 [−0,0100; −0,0000] | Đạt | 0,001 [−0,004; 0,006] |
| NB lân cận | T2 | −0,0103 [−0,0166; −0,0041] | Đạt | 0,012 [0,004; 0,021] |
| NB tổ hợp | T1 | −0,0131 [−0,0177; −0,0083] | Đạt | 0,006 [0,001; 0,012] |
| NB tổ hợp | T2 | −0,0124 [−0,0191; −0,0059] | Đạt | 0,016 [0,007; 0,025] |

NB lân cận ở T1 đạt rất sát: đầu trên của khoảng gần bằng 0. Kết quả này nên được đọc dè dặt.

**So với Random Forest** (phụ, khoảng 95%):

| Phương án | Tập | Hiệu Log Loss | Hiệu Macro-F1 |
|---|---|---|---|
| NB chọn biến | T1 | 0,003 [−0,001; 0,007] | 0,010 [0,003; 0,016] |
| NB chọn biến | T2 | 0,000 [−0,004; 0,005] | −0,006 [−0,015; 0,003] |
| NB lân cận | T1 | 0,001 [−0,002; 0,004] | 0,006 [0,001; 0,011] |
| NB lân cận | T2 | −0,006 [−0,010; −0,002] | 0,002 [−0,006; 0,010] |
| NB tổ hợp | T1 | −0,007 [−0,009; −0,005] | 0,011 [0,007; 0,016] |
| NB tổ hợp | T2 | −0,008 [−0,012; −0,005] | 0,006 [−0,001; 0,013] |

## 3. Từng cửa sổ của T1

Log Loss, cửa sổ 1 là cũ nhất và học từ ít bài nhất:

| Mô hình | 1 | 2 | 3 | 4 | 5 |
|---|---:|---:|---:|---:|---:|
| Mô hình cuối, học lại T | 0,650 | 0,631 | 0,637 | 0,628 | 0,611 |
| Logistic Regression | 0,701 | 0,641 | 0,635 | 0,617 | 0,604 |
| Random Forest | 0,675 | 0,622 | 0,623 | 0,609 | 0,596 |
| NB chọn biến | 0,667 | 0,625 | 0,636 | 0,605 | 0,607 |
| NB lân cận | 0,690 | 0,618 | 0,628 | 0,598 | 0,597 |
| NB tổ hợp | 0,678 | 0,615 | 0,615 | 0,596 | 0,587 |

Ở cửa sổ 1, NB tổ hợp chỉ đạt Macro-F1 0,543, mô hình cuối 0,595. Từ cửa sổ 2, khi có trên 10.000 bài để học, NB tổ hợp luôn có Log Loss thấp nhất. Cửa sổ 1 vừa ít bài học vừa có thay đổi theo thời gian, nên chưa tách được nguyên nhân nào là chính.

## 4. Riêng các bài chưa dùng khi phát triển

| Phương án | Tập | Số bài | Hiệu Log Loss [95%] | Hiệu Macro-F1 [95%] |
|---|---|---:|---|---|
| NB chọn biến | T1 | 5345 | −0,004 [−0,010; 0,001] | 0,014 [0,004; 0,024] |
| NB chọn biến | T2 | 1564 | −0,003 [−0,011; 0,005] | 0,010 [−0,011; 0,030] |
| NB lân cận | T1 | 5345 | −0,005 [−0,011; 0,002] | 0,002 [−0,008; 0,013] |
| NB lân cận | T2 | 1564 | −0,013 [−0,023; −0,003] | 0,019 [−0,002; 0,039] |
| NB tổ hợp | T1 | 5345 | −0,012 [−0,018; −0,006] | 0,010 [−0,001; 0,020] |
| NB tổ hợp | T2 | 1564 | −0,014 [−0,024; −0,004] | 0,027 [0,006; 0,049] |

Chiều của Log Loss giống kết quả chung, nhưng ít bài nên khoảng rộng hơn. NB tổ hợp vẫn có khoảng nằm dưới 0 ở cả hai tập; NB chọn biến thì không. Các bài này đã được chấm một lần ở `report/33`, nên không phải bằng chứng độc lập hoàn toàn.

## 5. Cơ chế "chưa chắc"

Mức từ chối nhắm tới trả lời một nửa số bài:

| Phương án | Tập | Trả lời thực tế | Đúng, mọi bài | Đúng, bài được trả lời |
|---|---|---:|---:|---:|
| NB chọn biến | T1 | 46,5% | 65,1% | 73,6% |
| NB chọn biến | T2 | 50,7% | 66,9% | 76,2% |
| NB lân cận | T1 | 47,1% | 65,0% | 73,9% |
| NB lân cận | T2 | 53,8% | 67,6% | 75,6% |
| NB tổ hợp | T1 | 46,0% | 65,7% | 75,0% |
| NB tổ hợp | T2 | 52,2% | 67,9% | 76,8% |

## 6. Kết luận và giới hạn

- NB tổ hợp là bản bền nhất theo thời gian, với điều kiện có đủ bài để học.
- NB chọn biến vẫn đáng dùng nếu cần giải thích: không thấy kém mô hình cuối khi gộp các cửa sổ, và dùng ít biến hơn. Nhưng không nên nói rằng nó đã được chứng minh là tốt hơn trên bài tương lai.
- Mỗi mô hình học một lần rồi chấm một khối bài kế tiếp; ở T2 khối này dài 125 ngày. Chưa biết kết quả nếu để lâu hơn mà không học lại.
- Phần lớn bài của T1 và T2 từng nằm trong tập huấn luyện dùng để chọn phương án (mục 1).

## 7. Chạy lại

Lệnh `docker compose run --rm lab python src/run_final_improvement_time.py --cham` tính lại chỉ số từ dự đoán đã lưu.
