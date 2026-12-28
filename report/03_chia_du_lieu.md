# Chia dữ liệu và khóa giao thức đánh giá

## 1. Hai giao thức

Hai cách chia được cố định trước khi huấn luyện mô hình chính thức nào (Bảng 1).

**Bảng 1. Hai giao thức chia 39.643 bài**

| Giao thức | Phần phát triển | Phần kiểm thử | Vai trò |
|---|---:|---:|---|
| Ngẫu nhiên, phân tầng 80/20, hạt giống 42 | 31.714 | 7.929 | Đánh giá chính |
| Theo thời gian, mốc `timedelta` = 132 | 31.692 bài cũ (`timedelta` > 132) | 7.951 bài mới (20,06%) | Kiểm tra độ bền |

Ở giao thức ngẫu nhiên, việc phân tầng giữ tỷ lệ Popular của tập huấn luyện ở mức 53,36%, bằng tỷ lệ chung. Tập huấn luyện được chia tiếp thành 5 fold phân tầng (bốn fold 6.343 bài, một fold 6.342 bài). Mọi mô hình dùng chung 5 fold này nên có thể so sánh theo cặp trên từng fold.

Ở giao thức thời gian, các bài có cùng `timedelta` luôn nằm cùng một phía. Tỷ lệ Popular là 54,7% ở phần bài cũ và 48,0% ở phần bài mới, nên kết quả của giao thức này phải được đọc kèm tỷ lệ lớp.

Ngày đăng được lấy theo `timedelta`, không theo ngày trong địa chỉ bài viết. Hai nguồn này lệch nhau từ 1 đến 5 ngày ở 9.462 bài (23,9%). Thứ trong tuần suy từ `timedelta`, với ngày thu thập 08/01/2015, trùng với các biến `weekday_is_*` ở toàn bộ dữ liệu; ngày trong địa chỉ chỉ trùng ở 76,1% số bài. Hệ quả của lựa chọn này là một ngày theo địa chỉ (28/08/2014) có bài ở cả hai phía của mốc chia.

## 2. Hai giao thức không độc lập

Hai giao thức chia cùng một dữ liệu. Có 6.365 trong 7.929 bài của tập kiểm thử ngẫu nhiên nằm trong phần bài cũ. Vì vậy, chạy kiểm định chéo theo thời gian trên phần bài cũ trước khi khóa cấu hình cũng là chấm điểm trên tập kiểm thử. Nghiên cứu chỉ chạy các đánh giá theo thời gian sau khi khóa cấu hình và sau khi chấm tập kiểm thử ngẫu nhiên. Phần bài mới cũng không phải dữ liệu hoàn toàn chưa xem, vì 6.387 trong 7.951 bài (80,3%) đã nằm trong tập huấn luyện ngẫu nhiên dùng ở giai đoạn thăm dò.

## 3. Khóa và chống dùng nhầm tập kiểm thử

Kết quả chia được lưu thành ba tệp trong `configs/` và nhận diện bằng mã băm SHA-256 (Bảng 2). Mỗi lần đọc, chương trình tính lại mã băm và dừng nếu tệp đã thay đổi. Chạy lại chương trình chia trong cùng môi trường cho ra ba tệp trùng từng byte.

**Bảng 2. Mã băm của ba tệp chia dữ liệu**

| Tệp | SHA-256 |
|---|---|
| `chia_ngau_nhien.csv` | `76e2493382e79c748b775e343ceaa4ab47836958c7fc374985719e634774b959` |
| `chia_thoi_gian.csv` | `6332cda2504fb977606568b30e59b71e02670fad32787b48c42a403ec003a952` |
| `fold.csv` | `1eb447df352a9c8568ed3c6e210db8d38b73423ccaee637415ca08891271d8aa` |

Hàm đọc dữ liệu mặc định chỉ trả về tập huấn luyện. Tập kiểm thử ngẫu nhiên và cả hai phần của giao thức thời gian chỉ được trả về khi thỏa đồng thời hai điều kiện: lời gọi hàm cho phép rõ ràng, và kho mã nguồn đã có nhãn `khoa-cau-hinh` đánh dấu thời điểm khóa cấu hình. Cơ chế này ngăn sử dụng nhầm; nó không thay thế được việc tuân thủ giao thức, vì tệp dữ liệu gốc vẫn chứa toàn bộ các bài.

Nguồn số liệu: `results/chia_du_lieu/thong_ke.csv` và ba tệp trong `configs/`, sinh bằng `src/split.py`.
