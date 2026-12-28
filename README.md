# NAIVE_BAYES

Mã nguồn đề tài **"Ứng dụng các phương pháp tính toán số nhằm tối ưu mô hình Naive Bayes trong dự đoán mức độ phổ biến của tin tức trực tuyến"**.

Bài toán: phân loại nhị phân có giám sát. Từ các đặc trưng của một bài viết trên Mashable, dự đoán bài đó có đạt từ 1.400 lượt chia sẻ trở lên hay không.

Trạng thái: đã làm sạch, chia và khám phá dữ liệu, đã có mã tiền xử lý; **chưa có kết quả mô hình chính thức**.

## 1. Dữ liệu

Repo không chứa dữ liệu gốc (CSV 24 MB). Tải từ UCI Machine Learning Repository:

- Trang mô tả: <https://archive.ics.uci.edu/dataset/332/online+news+popularity>
- File nén: <https://archive.ics.uci.edu/static/public/332/online+news+popularity.zip>

Giải nén để thư mục dữ liệu nằm **cạnh** repo:

```text
LAB1/
  NAIVE_BAYES/              # repo này
  OnlineNewsPopularity/     # giải nén từ file zip
    OnlineNewsPopularity.csv
    OnlineNewsPopularity.names
  thuc_nghiem_tham_do/      # mã và số thăm dò, không có trong repo
```

SHA-256 của bản dùng trong đề tài:

| File | SHA-256 |
|---|---|
| `OnlineNewsPopularity.csv` | `b66d9088632308cc27fa35af847650d174a5a50503987c4e511de94a99d1c218` |
| `OnlineNewsPopularity.names` | `7a50337dec4e453988d79052e7ade89bfa1f28d15834e45f72d923001fa6aff2` |

Kiểm tra trên PowerShell: `Get-FileHash ..\OnlineNewsPopularity\OnlineNewsPopularity.csv`

`thuc_nghiem_tham_do/` chỉ để nhóm đối chiếu trong lúc viết mã. Nếu tải repo về máy khác mà không có thư mục này thì tạo nó và đặt vào một file bất kỳ (ví dụ `trong.txt`), để kiểm tra "chỉ đọc" chạy được. Hai kiểm tra đối chiếu cách chia với bản thăm dò tự bỏ qua (`skipped`) khi không có `chi_so_chia.csv`; cách chia vẫn được kiểm tra bằng SHA-256.

## 2. Cài đặt và chạy

Cần Docker (có Docker Compose), không cần GPU. Chạy mọi lệnh trong thư mục repo:

| Việc | Lệnh |
|---|---|
| Tạo môi trường (và sau mỗi lần sửa `requirements.txt`) | `docker compose build lab` |
| Chạy kiểm tra | `docker compose run --rm lab pytest tests/ -q` |
| Làm sạch, lập từ điển dữ liệu | `docker compose run --rm lab python src/data.py` |
| Sinh lại file chia, đối chiếu SHA-256, thống kê cách chia | `docker compose run --rm lab python src/split.py` |
| Bảng và hình khám phá dữ liệu | `docker compose run --rm lab python src/eda.py` |
| Biến đổi số: bảng độ lệch, lambda Yeo-Johnson | `docker compose run --rm lab python src/preprocessing.py` |
| Rời rạc hóa: K_i thực tế, số chiều FS0/FS1/FS2 | `docker compose run --rm lab python src/discretization.py` |
| Chạy một file | `docker compose run --rm lab python src/ten_file.py` |

Trong container:

| Đường dẫn | Thư mục trên máy | Quyền |
|---|---|---|
| `/lab` | repo này | Đọc, ghi |
| `/data/goc` | `../OnlineNewsPopularity` | Chỉ đọc |
| `/data/tham_do` | `../thuc_nghiem_tham_do` | Chỉ đọc |

Dùng Git Bash trên Windows: đối số bắt đầu bằng `/data/...` bị tự đổi thành `C:/Program Files/Git/data/...` nên lệnh báo không tìm thấy file. Hãy dùng PowerShell, hoặc đặt `MSYS_NO_PATHCONV=1` trước lệnh. Đường dẫn viết bên trong mã Python không bị ảnh hưởng.

## 3. Cấu trúc

| Thư mục | Nội dung |
|---|---|
| `src/` | Mã nguồn |
| `tests/` | Kiểm tra tự động |
| `configs/` | File chia dữ liệu, fold, cấu hình |
| `results/` | Bảng chỉ số, biểu đồ, log đo |
| `report/` | Các phần của báo cáo |
