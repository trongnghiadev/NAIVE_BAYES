# Môi trường thực nghiệm và khả năng tái lập

Các thí nghiệm của đề tài chạy trong một container Docker dựng từ image `python:3.12-slim` (Python 3.12.16 tại thời điểm dựng). Phiên bản của các thư viện dùng trực tiếp được ghim trong `requirements.txt` (Bảng 1). Thí nghiệm chỉ dùng CPU.

**Bảng 1. Các thư viện sử dụng trực tiếp**

| Thư viện | Phiên bản | Vai trò |
|---|---|---|
| NumPy | 2.5.5 | Tính toán mảng, kiểu số float32 và float64 |
| pandas | 3.1.1 | Đọc và xử lý bảng dữ liệu |
| SciPy | 1.18.1 | Đối chiếu Log-Sum-Exp và phương pháp Brent tự cài đặt |
| scikit-learn | 1.9.1 | Đối chiếu Naive Bayes tự cài đặt; các mô hình đối chứng |
| mpmath | 1.4.1 | Giá trị tham chiếu với độ chính xác tùy ý |
| Matplotlib | 3.11.2 | Vẽ biểu đồ |
| pytest | 9.2.0 | Kiểm tra tự động |

Dữ liệu gốc được giữ ngoài kho mã nguồn và gắn vào container ở chế độ chỉ đọc, nên chương trình không thể làm thay đổi dữ liệu trong quá trình thực nghiệm. Tệp `OnlineNewsPopularity.csv` được nhận diện bằng mã băm SHA-256 `b66d9088632308cc27fa35af847650d174a5a50503987c4e511de94a99d1c218`; người thực hiện lại có thể so sánh mã này để biết mình có dùng đúng bản dữ liệu của nghiên cứu hay không.

Ba điều kiện của môi trường được kiểm tra bằng bộ kiểm tra tự động (`pytest`), chạy trước mỗi đợt thí nghiệm: (i) Python thuộc nhánh 3.12 và các thư viện dùng trực tiếp trùng với phiên bản đã khai báo; (ii) mã băm của dữ liệu gốc không đổi; (iii) thao tác ghi vào thư mục dữ liệu bị hệ thống tập tin từ chối.

Cách làm này cố định dữ liệu và phiên bản các thư viện dùng trực tiếp. Bản vá của Python và các thư viện gián tiếp có thể thay đổi khi dựng lại image. Ngoài ra, cách làm này không bảo đảm kết quả giống nhau đến từng bit trên các máy khác nhau, vì thư viện đại số tuyến tính có thể chọn tập lệnh khác nhau tùy bộ xử lý. Thời gian chạy phụ thuộc phần cứng nên được báo cáo kèm cấu hình máy.
