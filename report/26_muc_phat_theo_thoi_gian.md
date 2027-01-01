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
