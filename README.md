# NAIVE_BAYES

Mã nguồn đề tài **"Ứng dụng các phương pháp tính toán số nhằm tối ưu mô hình Naive Bayes trong dự đoán mức độ phổ biến của tin tức trực tuyến"**.

Bài toán: phân loại nhị phân có giám sát. Từ các đặc trưng của một bài viết trên Mashable, dự đoán bài đó có đạt từ 1.400 lượt chia sẻ trở lên hay không.

Trạng thái: đã có kết quả kiểm định chéo 5 fold trên tập huấn luyện của các mô hình cơ sở, thí nghiệm ổn định số, tối ưu tham số và hiệu chỉnh xác suất; **chưa chọn mô hình cuối, chưa chấm trên tập kiểm thử**.

| Mô hình | Macro-F1 | ROC-AUC | Log Loss |
|---|---:|---:|---:|
| M0b: xác suất cố định theo tỷ lệ lớp | 0,348 | 0,500 | 0,691 |
| M3: Gaussian NB + Yeo-Johnson | 0,618 | 0,682 | 1,368 |
| M6: Categorical NB, equal-frequency 3 khoảng (nhánh được chọn theo quy tắc đặt trước) | 0,641 | 0,690 | 0,821 |
| M6: Categorical NB, equal-frequency 10 khoảng | 0,647 | 0,702 | 0,885 |
| M4: M3 + tối ưu var_smoothing (*) | 0,600 | 0,664 | 0,662 |
| M7: M6 3 khoảng + tối ưu alpha (*) | 0,618 | 0,680 | 0,642 |
| M10: M6 3 khoảng + Temperature Scaling | 0,641 | 0,690 | 0,635 |
| M10b: M6 3 khoảng + Platt | 0,638 | 0,690 | 0,634 |
| M6 10 khoảng + Temperature Scaling (đối chứng) | 0,647 | 0,702 | 0,627 |
| M11: Naive Bayes hỗn hợp | 0,647 | 0,696 | 0,889 |
| M12: Logistic Regression (đối chứng) | 0,654 | 0,710 | 0,622 |
| M13: Random Forest (đối chứng) | 0,668 | 0,733 | 0,606 |

(*) Tham số được chọn trên chính 5 fold dùng để chấm nên kết quả lạc quan. Tham số của M10 và M10b được chọn bên trong phần học của từng fold.

Cách đọc: `report/10_hon_hop_va_doi_chung.md` (mô hình cơ sở), `report/12_on_dinh_so.md` (Log-Sum-Exp), `report/14_so_sanh_toi_uu.md` (Grid Search, Golden Section, Brent), `report/15_hieu_chinh_xac_suat.md` (hiệu chỉnh).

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
| Chỉ số đánh giá, baseline M0 và M0b | `docker compose run --rm lab python src/evaluation.py` |
| Gaussian NB: M1, M1b, M2, M3 | `docker compose run --rm lab python src/run_gaussian.py` |
| Categorical NB: M5, M6 với 3/5/7/10 khoảng | `docker compose run --rm lab python src/run_categorical.py` |
| NB hỗn hợp M11, đối chứng M12, M13 (chạy sau ba lệnh trên) | `docker compose run --rm lab python src/run_mixed_controls.py` |
| Ổn định số N1, N2 | `docker compose run --rm lab python src/run_stability.py` |
| So sánh phương pháp tối ưu O1; M4, M7 (6–7 phút) | `docker compose run --rm lab python src/run_optimization.py` |
| Như trên, không đo lại thời gian (khoảng 2 phút) | `docker compose run --rm -e BO_DO_THOI_GIAN=1 lab python src/run_optimization.py` |
| Hiệu chỉnh M10, M10b (chạy sau khi có kết quả O1) | `docker compose run --rm lab python src/run_calibration.py` |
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

Mỗi thư mục kết quả mô hình (`results/m0`, `gaussian`, `categorical`, `doi_chung`, `toi_uu`, `hieu_chinh`) có:

- `chi_so_fold.csv`: chỉ số từng fold, fold đánh số 1-5 (fold k ứng với giá trị k-1 trong `configs/fold.csv`).
- `tong_hop.csv`: trung bình, độ lệch chuẩn giữa fold, sai số chuẩn.
- `du_doan_<mã>.csv`: dự đoán ngoài fold của từng bài huấn luyện. `log_odds` giữ 8 và `p_popular` giữ 6 chữ số có nghĩa; chỉ số được tính trước khi làm tròn.
- `thoi_gian.csv`, `o1_thoi_gian.csv`, `o1_nhiet_do_thoi_gian.csv`, `o1_cau_hinh_may.csv`: thời gian chạy và điều kiện đo, thay đổi theo máy và mỗi lần chạy. Các file khác chạy lại cho kết quả như cũ.
