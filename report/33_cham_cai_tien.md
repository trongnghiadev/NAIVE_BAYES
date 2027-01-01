# Chấm ba phương án cải tiến trên tập kiểm tra

Phân tích bổ sung, làm sau bản `v1.0`. Mô hình cuối M9 và các kết quả đã công bố giữ nguyên.

## Tóm tắt

**Cả ba phương án đều tốt hơn mô hình cuối và đạt tiêu chí đặt trước.**

- **NB chọn biến** vẫn là Naive Bayes thuần: Log Loss 0,629 → 0,618, Macro-F1 0,648 → 0,658.
- **NB tổ hợp** tốt nhất: Log Loss 0,604, Macro-F1 0,664. Log Loss thấp hơn cả Random Forest (0,611); về Macro-F1 thì chưa phân biệt được với Random Forest.
- **Cơ chế "chưa chắc"** giữ được tác dụng: NB chọn biến trả lời một nửa số bài thì đúng 74,0%, so với 66,0% khi trả lời hết.
- Mức cải thiện trên tập kiểm tra nhỏ hơn mức thấy khi phát triển, đúng như thường gặp khi chọn phương án tốt nhất trong nhiều phương án.

## 1. Quy trình

Ba phương án, tiêu chí, mức "chưa chắc" và mã băm của mã nguồn được khóa trong `configs/khoa_cai_tien.json`, push và gắn tag `khoa-cai-tien` trước khi chấm. Mô hình học trên 31.714 bài huấn luyện. Tập kiểm tra 7.929 bài được chấm một lần; dự đoán từng bài được ghi trước khi tính chỉ số (`results/kiem_thu_cai_tien/nhat_ky_chay.jsonl`). Nhãn và lượt chia sẻ của bài kiểm tra bị che trước khi vào mô hình.

Tập kiểm tra này từng được chấm một lần cho M0–M13. Nhóm đã biết kết quả đó, nhưng không dùng tập này để thiết kế hay chọn ba phương án ở đây.

## 2. Kết quả

| Mô hình | Accuracy | Macro-F1 [95%] | ROC-AUC | Log Loss | ECE |
|---|---:|---|---:|---:|---:|
| M9: mô hình cuối | 0,650 | 0,648 [0,637; 0,658] | 0,699 | 0,629 | 0,024 |
| Logistic Regression | 0,658 | 0,655 [0,644; 0,666] | 0,712 | 0,622 | 0,011 |
| Random Forest | 0,662 | 0,657 [0,647; 0,668] | 0,725 | 0,611 | 0,022 |
| NB chọn biến | 0,660 | 0,658 [0,648; 0,669] | 0,715 | 0,618 | 0,013 |
| NB lân cận | 0,666 | 0,662 [0,652; 0,672] | 0,727 | 0,608 | 0,016 |
| NB tổ hợp | 0,668 | 0,664 [0,654; 0,675] | 0,731 | 0,604 | 0,012 |

Mọi mô hình dùng ngưỡng 0,5 trong bảng này. M9 ở ngưỡng đã khóa 0,508 cũng có Macro-F1 0,648.

**So với mô hình cuối.** Kiểm định chính là Log Loss, hiệu chỉnh Holm trên ba phương án.

| Phương án | Hiệu Log Loss [95%] | p (Holm) | Hiệu Macro-F1 [95%] | p, chưa hiệu chỉnh |
|---|---|---:|---|---:|
| NB chọn biến | −0,011 [−0,015; −0,008] | 0,0003 | 0,011 [0,003; 0,018] | 0,0105 |
| NB lân cận | −0,021 [−0,025; −0,017] | 0,0003 | 0,014 [0,006; 0,022] | 0,0006 |
| NB tổ hợp | −0,025 [−0,030; −0,020] | 0,0003 | 0,017 [0,008; 0,026] | 0,0004 |

**So với mô hình đối chứng** (phụ, chưa hiệu chỉnh cho nhiều kiểm định):

| Phương án | Đối chứng | Hiệu Log Loss [95%] | p | Hiệu Macro-F1 [95%] | p |
|---|---|---|---:|---|---:|
| NB chọn biến | Logistic Regression | −0,004 [−0,009; 0,001] | 0,1394 | 0,003 [−0,006; 0,012] | 0,4891 |
| NB chọn biến | Random Forest | 0,007 [0,003; 0,011] | 0,0024 | 0,001 [−0,007; 0,009] | 0,8373 |
| NB lân cận | Logistic Regression | −0,014 [−0,019; −0,008] | 0,0001 | 0,007 [−0,002; 0,016] | 0,1208 |
| NB lân cận | Random Forest | −0,003 [−0,006; 0,001] | 0,1707 | 0,005 [−0,003; 0,012] | 0,2168 |
| NB tổ hợp | Logistic Regression | −0,017 [−0,022; −0,012] | 0,0001 | 0,009 [0,001; 0,018] | 0,0316 |
| NB tổ hợp | Random Forest | −0,006 [−0,010; −0,003] | 0,0011 | 0,007 [−0,000; 0,014] | 0,0638 |

**Chỉ kết luận khi đủ chắc chắn:**

| Phương án | Mục tiêu | Trả lời thực tế | Đúng, mọi bài | Đúng, bài được trả lời |
|---|---:|---:|---:|---:|
| NB chọn biến | 80% | 80,9% | 66,0% | 68,9% |
| NB chọn biến | 50% | 50,8% | 66,0% | 74,0% |
| NB lân cận | 80% | 81,0% | 66,6% | 69,7% |
| NB lân cận | 50% | 50,7% | 66,6% | 75,3% |
| NB tổ hợp | 80% | 80,5% | 66,8% | 70,4% |
| NB tổ hợp | 50% | 50,9% | 66,8% | 76,1% |

## 3. Nên dùng bản nào

- **Cần giải thích được:** NB chọn biến. Mỗi biến cộng một lượng bằng chứng, chỉ một hệ số chung.
- **Cần dự đoán tốt nhất:** NB tổ hợp. Đổi lại, nó gồm bốn mô hình, chạy lâu hơn nhiều và khó giải thích.

## 4. Giới hạn

- Các bài kiểm tra cùng giai đoạn với bài huấn luyện. Kết quả trên bài đăng sau ở `report/34_cham_theo_thoi_gian.md`: NB tổ hợp và NB lân cận đạt tiêu chí, NB chọn biến thì chưa.
- Các phương án dùng nhóm biến từ khóa và bài được dẫn, chưa xác minh được là có sẵn trước khi đăng.
- Biến thứ hạng 60 ngày của một bài dùng đặc trưng của các bài đăng trước nó, kể cả bài kiểm tra, nhưng không dùng nhãn.
- Kết quả chung vẫn khiêm tốn: đúng khoảng hai phần ba số bài.

## 5. Chạy lại

Lệnh `docker compose run --rm lab python src/run_final_improvement.py --cham` chỉ tính lại chỉ số từ dự đoán đã lưu, không học lại mô hình.
