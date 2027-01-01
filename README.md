# NAIVE_BAYES

Mã nguồn đề tài **"Ứng dụng các phương pháp tính toán số nhằm tối ưu mô hình Naive Bayes trong dự đoán mức độ phổ biến của tin tức trực tuyến"**.

Bài toán: phân loại nhị phân có giám sát. Từ các đặc trưng của một bài viết trên Mashable, dự đoán bài đó có đạt từ 1.400 lượt chia sẻ trở lên hay không.

Trạng thái: đã có kết quả kiểm định chéo 5 fold trên tập huấn luyện của các mô hình cơ sở, thí nghiệm ổn định số, tối ưu tham số, hiệu chỉnh xác suất, nested CV, phân tích bổ trợ và thí nghiệm mở rộng. Cấu hình đã khóa (tag `khoa-cau-hinh`); tập kiểm thử, T1 và T2 đã được chấm **đúng một lần**, kết quả nằm trong `results/kiem_thu/`.

Mô hình cuối (M9): Categorical NB, equal-frequency 10 khoảng, alpha = 1, Temperature Scaling T = 3,817, ngưỡng tau = 0,508. Nested CV của toàn bộ quy trình chọn: Macro-F1 0,648, Log Loss 0,627. Trên tập kiểm thử: Macro-F1 0,648, Log Loss 0,629. Random Forest (đối chứng) đạt 0,657 và 0,611.

Báo cáo đầy đủ: `report/tong_hop/bao_cao.pdf`.

Demo: mở `demo/demo.html` bằng trình duyệt, không cần mạng. Trang hiện dự đoán của 40 bài kiểm thử rút ngẫu nhiên, xác suất trước và sau hiệu chỉnh, và các đặc trưng ảnh hưởng mạnh nhất. Sinh lại: `docker compose run --rm lab python demo/tao_demo.py`.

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

Cách đọc: `report/10_hon_hop_va_doi_chung.md` (mô hình cơ sở), `report/12_on_dinh_so.md` (Log-Sum-Exp), `report/14_so_sanh_toi_uu.md` (Grid Search, Golden Section, Brent), `report/15_hieu_chinh_xac_suat.md` (hiệu chỉnh), `report/16_nguong_va_nested_cv.md` (ngưỡng, chọn mô hình), `report/17_phan_tich_bo_tro.md` (chọn biến, bỏ nhóm biến nghi ngờ), `report/18_thi_nghiem_mo_rong.md` (Kahan, isotonic, MDLP, PCA), `report/19_kiem_dinh_va_quy_trinh_cham.md` (kiểm định, cách chấm), `report/21_ket_qua_kiem_thu.md` (kết quả kiểm thử), `report/22_phan_tich_ket_qua.md` (phân tích lỗi, trả lời câu hỏi nghiên cứu), `report/24_kiem_tra_tai_lap.md` (chạy lại trên bản tải mới), `report/25_thu_nghiem_cai_tien.md` (thử hai cải tiến sau khi chấm, chỉ dùng tập huấn luyện), `report/26_muc_phat_theo_thoi_gian.md` (chọn mức phạt theo thời gian), `report/27_nghien_cuu_cai_tien.md` (nghiên cứu cải tiến: nới giả định độc lập, học lại hằng tháng), `report/28_du_lieu_va_naive_bayes.md` (giới hạn của dữ liệu, Naive Bayes chọn biến từng bước), `report/29_ghep_bien.md` (ghép biến, đường học theo số bài), `report/30_bai_gan_nguong.md` (bài gần 1.400 lượt, cơ chế "chưa chắc"), `report/31_naive_bayes_dia_phuong.md` (biến hàng xóm, Naive Bayes địa phương), `report/32_bang_chung_theo_bien.md` (dấu hiệu của bài phổ biến), `report/33_cham_cai_tien.md` (**chấm ba cải tiến trên tập kiểm tra**), `report/34_cham_theo_thoi_gian.md` (chấm trên bài đăng sau, T1 và T2).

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
| Ngưỡng tau, nested CV, chọn mô hình cuối | `docker compose run --rm lab python src/run_nested_cv.py` |
| Phân tích bổ trợ M8, A1, A2 (chạy sau khi có kết quả O1; khoảng 2 phút) | `docker compose run --rm lab python src/run_ablation.py` |
| Thí nghiệm mở rộng N3, N4, M10c, E1, E2 (khoảng 6 phút) | `docker compose run --rm lab python src/run_extensions.py` |
| Mô phỏng mức sai loại I của kiểm định | `docker compose run --rm lab python src/hypothesis_tests.py` |
| Sinh cấu hình khóa, bản nháp | `docker compose run --rm lab python src/khoa.py` |
| Chạy khô chương trình chấm, chỉ dùng train (sau lệnh trên) | `docker compose run --rm lab python src/run_final.py --chay-kho` |
| Thử phần phân tích trên kết quả chạy khô (giữ dự đoán ở `/tmp` của container) | `docker compose run --rm lab sh -c "python src/run_final.py --chay-kho --thu-muc /tmp/kho && python src/run_analysis.py --chay-kho /tmp/kho"` |
| Thử nghiệm cải tiến sau khi chấm (khoảng 3 phút) | `docker compose run --rm lab python src/run_improvements.py` |
| Chọn mức phạt theo thời gian (khoảng 1 phút) | `docker compose run --rm lab python src/run_time_penalty.py` |
| Nghiên cứu cải tiến: một số cấu hình (toàn bộ 69 cấu hình mất khoảng một giờ) | `docker compose run --rm lab python src/run_research.py --chay C0 C1 K20` |
| Dữ liệu và Naive Bayes thuần (khoảng 20 phút) | `docker compose run --rm lab sh -c "python src/run_research_data.py --chay && python src/run_research_data.py --phan-tich && python src/run_research_data.py --kiem-chung"` |
| Dấu hiệu của bài phổ biến | `docker compose run --rm lab python src/run_evidence.py` |
| Tính lại chỉ số của ba cải tiến từ dự đoán đã lưu | `docker compose run --rm lab python src/run_final_improvement.py --cham` |
| Như trên, cho T1 và T2 | `docker compose run --rm lab python src/run_final_improvement_time.py --cham` |
| Đường học theo số bài (khoảng 3 phút) | `docker compose run --rm lab python src/run_research_data.py --luong-du-lieu` |
| Nghiên cứu cải tiến: xác nhận, học lại hằng tháng, độ bền (khoảng 1, 4 và 12 phút) | `docker compose run --rm lab sh -c "python src/run_research_confirm.py && python src/run_research_monthly.py && python src/run_research_robust.py"` |
| Chạy một file | `docker compose run --rm lab python src/ten_file.py` |

### Khóa cấu hình và chấm tập kiểm thử

Chỉ làm một lần. Từ lúc khóa đến khi chấm xong cả ba phần, không sửa `src/`, `configs/`, `requirements.txt`, `Dockerfile`, `compose.yaml`.

1. Khóa: `docker compose run --rm lab python src/khoa.py --that`, sinh `configs/khoa.json` và `configs/khoa_manifest.json`. Nếu lệnh báo khác bản nháp thì dừng lại xem.
2. Commit, gắn tag `khoa-cau-hinh`, rồi push cả commit và tag **trước khi chấm**.
3. Kiểm tra, cả ba lệnh đều phải đạt:
   - `git status --porcelain` không in gì.
   - `git diff --exit-code khoa-cau-hinh -- src configs requirements.txt Dockerfile compose.yaml` không in gì.
   - `git ls-tree -r --name-only khoa-cau-hinh -- configs/khoa.json configs/khoa_manifest.json src/run_final.py src/khoa.py src/locked_config.py` in đủ năm file.
4. Chấm lần lượt ba phần test, T1, T2 bằng `src/run_final.py`; cách gọi ghi ở đầu file đó.
5. Lập bảng và hình: `docker compose run --rm lab python src/run_analysis.py`. Phân tích khám phá, viết sau khi xem kết quả: `docker compose run --rm lab python src/run_exploration.py`.

Kết quả ghi vào `results/kiem_thu/` và `results/phan_tich/`. Chương trình chấm từ chối chạy khi thiếu tag, khi mã khác bản khóa, khi sai thứ tự hoặc khi phần đó đã chấm.

Khi có lỗi:

| Tình huống | Cách xử lý |
|---|---|
| Lỗi bên ngoài mã (ví dụ thiếu bộ nhớ), chưa có file dự đoán | Xử lý nguyên nhân, chạy lại với `--chay-lai "lý do"` |
| Lỗi bên ngoài mã, đã có file dự đoán | Chạy lại đúng lệnh cũ; chương trình tính tiếp từ file đó |
| Lỗi trong mã | Giữ nguyên tag cũ và file dự đoán nếu có. Chỉ sửa đúng chỗ lỗi, không đổi tham số. Chạy `src/khoa.py --bo-sung "lý do"`, commit, gắn tag `khoa-cau-hinh-2`, push, xem `git diff khoa-cau-hinh khoa-cau-hinh-2 -- src requirements.txt Dockerfile compose.yaml` để chắc chỉ có chỗ sửa lỗi, rồi chạy lại như hai dòng trên. Ghi sai lệch vào báo cáo |
| Lỗi mã lần thứ hai | Chương trình chỉ hỗ trợ một lần bổ sung. Không xóa hay di chuyển hai tag cũ; bản kê bổ sung cũ đã nằm trong lịch sử git. Sửa tay, gắn tag mới và mô tả đầy đủ trong báo cáo |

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
| `report/` | Các phần của báo cáo; bản ghép ở `report/tong_hop/` |
| `demo/` | Trang demo và chương trình sinh trang |

`results/chay_kho/` là kết quả chạy thử chương trình chấm trên tập huấn luyện, **không phải kết quả của đề tài**. Các thư mục `nested`, `bo_tro`, `mo_rong` ứng với `report/16`, `17`, `18`.

Mỗi thư mục kết quả mô hình (`results/m0`, `gaussian`, `categorical`, `doi_chung`, `toi_uu`, `hieu_chinh`) có:

- `chi_so_fold.csv`: chỉ số từng fold, fold đánh số 1-5 (fold k ứng với giá trị k-1 trong `configs/fold.csv`).
- `tong_hop.csv`: trung bình, độ lệch chuẩn giữa fold, sai số chuẩn.
- `du_doan_<mã>.csv`: dự đoán ngoài fold của từng bài huấn luyện. `log_odds` giữ 8 và `p_popular` giữ 6 chữ số có nghĩa; chỉ số được tính trước khi làm tròn.
- `thoi_gian.csv`, `o1_thoi_gian.csv`, `o1_nhiet_do_thoi_gian.csv`, `o1_cau_hinh_may.csv`: thời gian chạy và điều kiện đo, thay đổi theo máy và mỗi lần chạy. Các file khác chạy lại cho kết quả như cũ.
