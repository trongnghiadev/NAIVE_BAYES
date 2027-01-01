# Bài gần 1.400 lượt chia sẻ: cải thiện hay từ chối kết luận (khám phá)

Nối tiếp `report/29`. Chỉ dùng tập huấn luyện; tập kiểm tra, T1, T2 và mô hình đã khóa không bị đụng tới.

## Tóm tắt

- **Bài gần ngưỡng không đoán tốt hơn được với các biến hiện có.** Naive Bayes và Gradient Boosting học riêng vùng này chỉ đạt AUC 0,54–0,55, trong khi đoán mò là 0,5.
- **Cơ chế "chưa chắc" dùng được.** NB chọn biến chỉ trả lời khoảng một nửa số bài thì đúng 74,5–75,8%, so với 65,6–66,6% khi trả lời mọi bài. Nó đạt tiêu chí đặt trước ở cả bốn phép kiểm.
- Cơ chế này không làm bài khó thành dễ. Nó tránh kết luận khi bằng chứng yếu, nên luôn phải ghi kèm tỷ lệ bài được trả lời.

![Tỷ lệ đúng theo tỷ lệ bài được trả lời](../results/nghien_cuu_du_lieu/tu_choi.png)

## 1. Kế hoạch, ghi trước khi chạy

**Phần A. Đoán trực tiếp vùng gần ngưỡng**

| Mã | Ý tưởng |
|---|---|
| NN3, NN5 | Học NB chọn biến với 3 ngưỡng (1.000; 1.400; 2.000) hoặc 5 ngưỡng (700; 1.000; 1.400; 2.000; 4.000), lấy trung bình log-odds rồi hiệu chỉnh lại theo nhãn 1.400. Một bài sát ngưỡng này thì không sát ngưỡng khác |
| CHUNG_VUNG | NB chọn biến chung, cộng thêm một NB chọn biến chỉ học bài có 1.000–1.999 lượt chia sẻ; hai hệ số học ngoài fold |
| VUNG_NB, VUNG_GBM, GBM_L | Chẩn đoán: mô hình chỉ học vùng 1.000–1.999 (Naive Bayes, Gradient Boosting) và Gradient Boosting học mọi bài. Nếu cả ba không tách được vùng này thì các biến hiện có gần như không chứa tín hiệu ở đó |

Chỉ số chính của vùng gần ngưỡng: AUC trên bài có 1.200–1.699 lượt chia sẻ, 5 fold phần phát triển. Chọn NN3, NN5 hoặc CHUNG_VUNG nếu AUC vùng này cao hơn NB chọn biến **và** đạt quy tắc của `report/28` (Log Loss 5 fold, Log Loss 30 ngày, Macro-F1 5 fold không xấu hơn). Không bản nào đạt thì dừng, không mở phần 30%.

**Phần B. Chỉ kết luận khi đủ chắc chắn**

Mô hình trả lời khi |p − 0,5| vượt một mức, còn lại ghi "chưa chắc". Mức này lấy từ phân vị của |p − 0,5|, **không dùng nhãn**, với hai mục tiêu: trả lời 80% và 50% số bài.

- Chia ngẫu nhiên: mức lấy từ dự đoán 5 fold của phần phát triển, áp lên 30% để riêng.
- Học lại mỗi 30 ngày: mức của mỗi kỳ lấy từ dự đoán các kỳ trước của phần phát triển; kỳ đầu không có quá khứ nên bỏ.

Mô hình chính là NB chọn biến; C0 và TB_3 để tham khảo. Cơ chế được coi là dùng được nếu, ở cả hai cách chấm và cả hai mục tiêu: tỷ lệ trả lời thực tế lệch mục tiêu không quá 5 điểm phần trăm, và tỷ lệ đúng trên bài được trả lời cao hơn tỷ lệ đúng trên mọi bài với khoảng tin cậy bootstrap 95% của hiệu nằm trên 0. Kết quả 5 fold của phần phát triển đã được xem trước khi viết kế hoạch này. Dự đoán trên 30% là các dự đoán đã có từ `report/28`.

## 2. Kết quả phần A

AUC trên 4.357 bài có 1.200–1.699 lượt chia sẻ, 5 fold.

| Mô hình | AUC [95%] | Hiệu so với mốc [95%] |
|---|---|---|
| NB chọn biến (mốc) | 0,542 [0,525; 0,558] |  |
| C0: mô hình cuối | 0,542 [0,525; 0,559] | 0,000 [−0,008; 0,009] |
| TB_3 | 0,556 [0,538; 0,573] | 0,014 [0,006; 0,023] |
| NN3 | 0,542 [0,525; 0,559] | −0,000 [−0,004; 0,004] |
| NN5 | 0,538 [0,521; 0,554] | −0,004 [−0,010; 0,002] |
| CHUNG_VUNG | 0,542 [0,526; 0,560] | 0,001 [−0,000; 0,002] |
| Naive Bayes chỉ học vùng | 0,542 [0,525; 0,559] | −0,000 [−0,013; 0,012] |
| Gradient Boosting chỉ học vùng | 0,547 [0,530; 0,564] | 0,006 [−0,012; 0,021] |
| Gradient Boosting học mọi bài | 0,552 [0,536; 0,568] | 0,010 [0,001; 0,019] |

NN3, NN5 và CHUNG_VUNG không đạt quy tắc: Log Loss khi học lại mỗi 30 ngày và Macro-F1 5 fold đều kém mốc. Không mở phần 30%. TB_3 nhỉnh hơn 0,014 AUC ở vùng này, nhưng mức 0,556 vẫn gần đoán mò.

## 3. Kết quả phần B

| Mô hình | Cách chấm | Mục tiêu | Trả lời thực tế | Đúng, mọi bài | Đúng, bài được trả lời | Hiệu [95%] | Đạt |
|---|---|---:|---:|---:|---:|---|---|
| NB chọn biến | Ngẫu nhiên | 80% | 80,4% | 66,6% | 70,0% | +3,3 [2,8; 3,8] | Có |
| NB chọn biến | Ngẫu nhiên | 50% | 49,1% | 66,6% | 75,8% | +9,2 [8,2; 10,2] | Có |
| NB chọn biến | 30 ngày | 80% | 81,4% | 65,6% | 68,5% | +3,0 [2,4; 3,5] | Có |
| NB chọn biến | 30 ngày | 50% | 50,9% | 65,6% | 74,5% | +8,9 [7,9; 10,0] | Có |
| C0: mô hình cuối | Ngẫu nhiên | 80% | 80,7% | 64,8% | 67,3% | +2,6 [2,1; 3,1] | Có |
| C0: mô hình cuối | Ngẫu nhiên | 50% | 49,0% | 64,8% | 72,9% | +8,2 [7,2; 9,2] | Có |
| C0: mô hình cuối | 30 ngày | 80% | 82,1% | 65,2% | 68,2% | +3,0 [2,5; 3,6] | Có |
| C0: mô hình cuối | 30 ngày | 50% | 51,8% | 65,2% | 73,0% | +7,8 [6,8; 8,8] | Có |
| TB_3 | Ngẫu nhiên | 80% | 80,0% | 67,9% | 71,4% | +3,6 [3,1; 4,1] | Có |
| TB_3 | Ngẫu nhiên | 50% | 50,0% | 67,9% | 77,6% | +9,7 [8,8; 10,7] | Có |
| TB_3 | 30 ngày | 80% | 80,0% | 66,4% | 70,0% | +3,6 [3,0; 4,2] | Có |
| TB_3 | 30 ngày | 50% | 48,8% | 66,4% | 76,3% | +9,9 [8,8; 11,0] | Có |

Hiệu tính bằng điểm phần trăm. NB chọn biến trả lời hai lớp với tỷ lệ gần bằng nhau, nên cơ chế không bỏ riêng lớp nào. Bài gần ngưỡng chiếm 19% mọi bài và vẫn chiếm 17% số bài được trả lời khi mục tiêu là 50%: mô hình không nhận ra được bài nào gần ngưỡng.

Giới hạn: phần 30% đã được mở nhiều lần, và dạng đường cong đã thấy trước trên phần phát triển.

## 4. Chạy lại

`docker compose run --rm lab sh -c "python src/run_research_data.py --chay VUNG_NB VUNG_GBM GBM_L NN3 NN5 CHUNG_VUNG && python src/run_research_abstain.py --vung --tu_choi"`
