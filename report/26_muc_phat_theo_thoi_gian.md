# Chọn mức phạt theo thứ tự thời gian (khám phá)

Tiếp nối `report/25`. Chỉ dùng tập huấn luyện; tập kiểm tra không được chấm lại.

## 1. Kế hoạch, ghi trước khi chạy

Ở `report/25`, bản có trọng số (C1) chọn mức phạt λ bằng fold **ngẫu nhiên**, nên không "biết" rằng dữ liệu sau này sẽ khác. Nó tốt trên 5 fold nhưng hỏng ở cửa sổ thời gian đầu.

**C4** giống hệt C1, chỉ đổi cách chọn λ: phần học được xếp theo ngày, chia 4 khối; học khối 1..k, chấm khối k+1, rồi lấy λ có Log Loss gộp thấp nhất. Lưới λ, cách học w và các tham số khác giữ nguyên.

Ba cách chấm: 5 fold đã khóa; 6 khối thời gian như lần trước; thêm 10 khối để xem kết luận có phụ thuộc cách cắt không.

**Cặp chính: C0 (mô hình cuối) → C4.** Tiêu chí giữ như lần trước:

1. Log Loss giảm ở cả 5 fold.
2. Macro-F1 trung bình 5 fold không giảm.
3. Theo thời gian (6 khối), Log Loss và Macro-F1 gộp đều không xấu đi.

Phần 10 khối dùng để kiểm tra độ chắc của tiêu chí 3, không thay cho nó.

**Hạn chế biết trước:** C4 được nghĩ ra sau khi thấy C1 hỏng trên chính các cửa sổ này. Vì vậy dù đạt cả ba tiêu chí, kết quả vẫn có thể lạc quan và cần dữ liệu mới để xác nhận.

## 2. Kết quả

**Hiệu và khoảng tin cậy bootstrap 95%.** Log Loss âm là tốt hơn, Macro-F1 dương là tốt hơn.

| Cặp | Chỉ số | 5 fold | 6 khối | 10 khối |
|---|---|---|---|---|
| C0 → C4 | Log Loss | −0,0142 [−0,0158; −0,0126] | +0,0051 [0,0024; 0,0078] | −0,0028 [−0,0046; −0,0009] |
| C0 → C4 | Macro-F1 | +0,0124 [0,0087; 0,0162] | −0,0046 [−0,0091; 0,0003] | −0,0003 [−0,0042; 0,0034] |
| C0 → C1 | Log Loss | −0,0145 [−0,0164; −0,0126] | +0,0055 [0,0023; 0,0087] | −0,0042 [−0,0065; −0,0019] |
| C0 → C1 | Macro-F1 | +0,0133 [0,0096; 0,0172] | −0,0044 [−0,0090; 0,0005] | +0,0032 [−0,0012; 0,0076] |
| C1 → C4 | Log Loss | +0,0003 [−0,0001; 0,0007] | −0,0004 [−0,0013; 0,0006] | +0,0014 [0,0006; 0,0022] |
| C1 → C4 | Macro-F1 | −0,0009 [−0,0027; 0,0009] | −0,0002 [−0,0028; 0,0022] | −0,0035 [−0,0058; −0,0010] |

| Tiêu chí cho C0 → C4 | Kết quả |
|---|---|
| Log Loss giảm ở cả 5 fold | Đạt |
| Macro-F1 trung bình không giảm | Đạt, tăng ở cả 5 |
| Theo thời gian (6 khối) không xấu đi | **Không** |

## 3. Nhận xét

- **Chọn λ theo thời gian không chữa được lỗi.** C4 gần như không khác C1. Mô hình cuối giữ nguyên.
- **Kết luận gộp phụ thuộc cách cắt.** Với 10 khối, C1 và C4 có Log Loss tốt hơn C0. Tiêu chí đã đặt trước là 6 khối nên vẫn tính là không đạt.
- **Được một điều:** λ lớn hơn, nên trên 5 fold số trọng số âm giảm từ 14–23 xuống 4–7 trong khi chỉ số gần như giữ nguyên.

**Vì sao hỏng (phân tích sau khi xem kết quả).** Không phải chỉ do ít dữ liệu: với 10 khối, C1 học 3.178 bài ở cửa sổ 1 mà Log Loss vẫn tốt hơn C0 (0,630 so với 0,637). Nó hỏng ở cửa sổ 2, trùng giai đoạn đã hỏng khi chia 6 khối. Ở đó tỷ lệ Popular tụt từ 60,1% lúc học xuống 45,4% lúc chấm. Với 6 khối, AUC của C1 ở cửa sổ hỏng là 0,694, gần bằng 0,698 của C0: thứ tự bài gần như không kém đi, chỉ mức xác suất chung bị đoán quá cao. λ không tác động lên hệ số chặn b, và phần học không có dấu hiệu nào về lần tụt này.

**Nếu làm tiếp:** cập nhật b bằng các bài mới nhất. Nhưng các cửa sổ này đã được xem hai lần, nên cần dữ liệu mới; thử thêm trên cùng dữ liệu dễ cho kết quả lạc quan.

Mã: `src/weighted_nb.py`, `src/run_time_penalty.py`. Kết quả: `results/muc_phat_thoi_gian/`.
