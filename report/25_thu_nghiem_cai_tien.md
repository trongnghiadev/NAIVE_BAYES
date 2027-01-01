# Thử nghiệm hai cải tiến (khám phá)

Phần này làm sau khi đề tài đã chấm tập kiểm tra, nên **không thay đổi kết quả chính, mô hình cuối hay tag `v1.0`**. Mọi số ở đây chỉ dùng tập huấn luyện. Tập kiểm tra không được chấm lại.

## 1. Kế hoạch, ghi trước khi chạy

| Mã | Cấu hình |
|---|---|
| C0 | Categorical NB 10 khoảng + Temperature Scaling (mô hình cuối, ngưỡng 0,5) |
| C1 | C0, mỗi đặc trưng có trọng số riêng |
| C2 | C0, thêm từ trong tiêu đề |
| C3 | Cả hai |
| M12, M13 | Logistic Regression, Random Forest như trong đề tài |
| M12_TD, M13_TD | M12, M13 được thêm cùng điểm tiêu đề, để so sánh công bằng |

Cố định trước: làm trơn α = 1 cho từ, bỏ từ có ở dưới 5 bài học, mức phạt λ chọn trong 13 giá trị từ 10⁻⁵ đến 10 bằng fold trong.

Hai cách chấm: 5 fold đã khóa; và theo thời gian (bài train xếp theo ngày, sáu khối, học các khối trước để chấm khối sau). Cách thứ hai cần thiết vì từ trong tiêu đề có thể lỗi thời.

**Ba cặp chính:** C0 → C1, C0 → C2, C1 → C3. Một cải tiến được coi là **có triển vọng** khi đạt cả ba điều:

1. Log Loss giảm ở cả 5 fold.
2. Macro-F1 trung bình 5 fold không giảm.
3. Theo thời gian, Log Loss và Macro-F1 gộp đều không xấu đi.

Không có p-value: dự đoán của các fold dùng phần học chồng nhau, và ý tưởng có phần đến từ kết quả kiểm tra.

## 2. Kết quả

**Bảng 1. Trên tập huấn luyện**

| Cấu hình | Macro-F1, 5 fold | Log Loss, 5 fold | Macro-F1, thời gian | Log Loss, thời gian |
|---|---:|---:|---:|---:|
| C0: mô hình cuối | 0,647 | 0,627 | 0,642 | 0,633 |
| C1: thêm trọng số | 0,660 | 0,613 | 0,637 | 0,639 |
| C2: thêm tiêu đề | 0,645 | 0,629 | 0,635 | 0,639 |
| C3: cả hai | 0,660 | 0,613 | 0,635 | 0,641 |
| Logistic Regression | 0,654 | 0,622 | 0,633 | 0,646 |
| M12 thêm tiêu đề | 0,655 | 0,622 | 0,633 | 0,648 |
| Random Forest | 0,668 | 0,606 | 0,636 | 0,630 |
| M13 thêm tiêu đề | 0,668 | 0,606 | 0,633 | 0,633 |

**Bảng 2. Ba cặp chính, hiệu và khoảng tin cậy bootstrap 95%**

| Cặp | Chỉ số | 5 fold | Theo thời gian | Riêng cửa sổ 2–5 (nghĩ ra sau) |
|---|---|---|---|---|
| C0 → C1 | Log Loss | −0,0145 [−0,0164; −0,0126] | +0,0055 [0,0023; 0,0087] | −0,0090 [−0,0112; −0,0068] |
| C0 → C1 | Macro-F1 | +0,0133 [0,0096; 0,0172] | −0,0044 [−0,0090; 0,0005] | +0,0084 [0,0035; 0,0134] |
| C0 → C2 | Log Loss | +0,0020 [0,0010; 0,0029] | +0,0058 [0,0044; 0,0072] | +0,0069 [0,0054; 0,0084] |
| C0 → C2 | Macro-F1 | −0,0021 [−0,0049; 0,0008] | −0,0072 [−0,0108; −0,0036] | −0,0094 [−0,0138; −0,0053] |
| C1 → C3 | Log Loss | −0,0001 [−0,0003; 0,0001] | +0,0021 [0,0012; 0,0030] | +0,0013 [0,0007; 0,0019] |
| C1 → C3 | Macro-F1 | −0,0002 [−0,0013; 0,0008] | −0,0029 [−0,0050; −0,0006] | −0,0036 [−0,0059; −0,0013] |

![Log Loss của các cấu hình](../results/cai_tien/cai_tien.png)

| Tiêu chí | C0 → C1 (trọng số) | C0 → C2 (tiêu đề) | C1 → C3 (tiêu đề, khi có trọng số) |
|---|---|---|---|
| Log Loss giảm ở cả 5 fold | Đạt | Không, tăng ở cả 5 | Không, giảm ở 4 |
| Macro-F1 trung bình không giảm | Đạt, tăng ở cả 5 | Không | Không |
| Theo thời gian không xấu đi | **Không** | Không | Không |

## 3. Nhận xét

- **Không cải tiến nào đạt đủ ba tiêu chí.** Mô hình cuối giữ nguyên.
- **Trọng số riêng** có lợi rõ trên 5 fold, nhưng hỏng ở cửa sổ thời gian đầu: Log Loss 0,747 so với 0,683. Ở đó mô hình học 5.292 bài cũ nhất, 62,3% là Popular, còn phần chấm chỉ có 47,3%. Từ cửa sổ 2, C1 tốt hơn C0 ở cả bốn cửa sổ. `report/26` cho thấy nguyên nhân không phải chỉ do ít dữ liệu, mà gắn với giai đoạn tỷ lệ Popular tụt mạnh.
- **Từ trong tiêu đề** không có ích. Trọng số học được chỉ khoảng 0,04.
- Có 14–23 trong 58 trọng số âm, nên không đọc từng trọng số như mức quan trọng. C1 là hồi quy logistic trên điểm của Naive Bayes, không còn là Naive Bayes thuần.
- **Đã làm tiếp:** chọn λ theo thứ tự thời gian, xem `report/26_muc_phat_theo_thoi_gian.md`.

Mã: `src/weighted_nb.py`, `src/run_improvements.py`. Kết quả: `results/cai_tien/`.
