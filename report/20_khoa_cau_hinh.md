# Khóa cấu hình

Phần này ghi lý do chọn từng tham số trước khi chấm tập kiểm thử. Mọi giá trị được sinh lại từ tập huấn luyện (31.714 bài, 5 fold cố định, seed 42) và lưu ở độ chính xác đầy đủ trong `configs/khoa.json`.

## 1. Quy tắc chọn

Quy tắc chung: tìm cấu hình có Macro-F1 trung bình cao nhất và độ lệch chuẩn s giữa các fold của nó; trong các cấu hình kém không quá s, lấy cấu hình có Log Loss thấp nhất.

**Bảng 1. Tham số đã khóa**

| Mô hình | Tham số | Cách chọn | Nguồn |
|---|---|---|---|
| M1, M1b, M2, M3 | var_smoothing = 10⁻⁹ | Giá trị mặc định | `results/gaussian/` |
| M4 | var_smoothing = 2,447 | Brent, cực tiểu Log Loss | `results/toi_uu/o1_so_sanh.csv` |
| M5 | 10 khoảng, α = 1 | Quy tắc chung trong các cấu hình equal-width | `results/categorical/tong_hop.csv` |
| M6 | 3 khoảng, α = 1 | Quy tắc chung trong tám cấu hình M5, M6; Log Loss trước hiệu chỉnh | `results/categorical/chon_nhanh.csv` |
| M7 | 3 khoảng, α = 9.709,3 | Nhánh của M6; Brent | `results/toi_uu/o1_so_sanh.csv` |
| M8 | Như M7, 30 biến theo Mutual Information | Quy tắc chung trên 10/20/30/40/58 biến | `results/bo_tro/m8_chon_k.csv` |
| M10 | Như M6, T = 3,383 | Brent trên dự đoán ngoài fold | `results/chay_kho/khoa_nhap.json` |
| M10b | Như M6, A = 0,293; B = 0,091 | Như M10 | `results/chay_kho/khoa_nhap.json` |
| M10c | Như M6, hàm bậc thang 114 mốc | Như M10 | `results/chay_kho/khoa_nhap.json` |
| M11 | 10 khoảng, α = 1, ngưỡng lặp 5% | Cố định trong đề cương | `results/doi_chung/` |
| M12 | C = 1, tối đa 2.000 vòng lặp | Mặc định | `results/doi_chung/` |
| M13 | 300 cây, ít nhất 5 bài mỗi lá | Cố định trong đề cương | `results/doi_chung/` |
| **M9** | **M6, 10 khoảng, α = 1, T = 3,817, τ = 0,508** | Quy tắc chung trong mười ứng viên; Log Loss sau hiệu chỉnh | `results/nested/chon_mo_hinh_cuoi.csv`, `mo_hinh_cuoi.csv` |

Các bản 10 khoảng của M6, M7, M10, M10b và M10c cũng được khóa để đối chứng. Mọi mô hình dùng bộ đặc trưng FS0, gồm 58 đặc trưng.

**M6 và M9 dùng số khoảng khác nhau** vì hai lần chọn so Log Loss khác nhau. Trước hiệu chỉnh, 3 khoảng có Log Loss thấp hơn (0,821 so với 0,885) và Macro-F1 chỉ kém 0,006, dưới s = 0,0065. Sau hiệu chỉnh, 10 khoảng tốt hơn ở cả hai chỉ số. Mô hình cuối luôn được hiệu chỉnh nên dùng cách so thứ hai. Việc chọn 3 khoảng sát ranh giới: mức kém 0,0062 gần bằng s.

## 2. Sáu cặp kiểm định

| Cặp | Chỉ số |
|---|---|
| M3 và M1b | Macro-F1 |
| M6 và M3 | Macro-F1 |
| M11 và M6, cùng 10 khoảng | Macro-F1 |
| M7 và M6 | Log Loss |
| M10 và M7 | Log Loss |
| M9 và chính nó ở ngưỡng 0,5 | Macro-F1 |

Mỗi cặp dùng 10.000 lần hoán vị, hai phía, hiệu chỉnh Holm, mức ý nghĩa 0,05. Khoảng tin cậy 95% lấy từ 1.000 lần bootstrap và được báo cáo riêng.

## 3. Cách chạy T1 và T2

- **Mô hình:** M1, M3, M6, M7, M10, M12 và M9, học lại trên phần học, giữ nguyên tham số đã khóa.
- **T1:** sáu khối thời gian, năm cửa sổ mở rộng. Số chính là chỉ số gộp năm cửa sổ.
- **T2:** học trên toàn bộ bài cũ, chấm trên bài mới.
- **Khoảng tin cậy:** bootstrap theo ngày đăng.
- **Phân tích phụ:** M9 và M10 với T học lại; M7 với α tỷ lệ theo cỡ phần học.

## 4. Những điều đã biết trước khi khóa

Các điểm sau ảnh hưởng đến cách đọc kết quả kiểm thử:

1. **Quy tắc chọn mô hình cuối có một phần được đặt sau khi xem kết quả.** Việc so Log Loss sau hiệu chỉnh được thêm vào khi đã có kết quả của M10 trên tập huấn luyện. Nested CV không loại được ảnh hưởng này; tập kiểm thử thì có.
2. **Tối ưu ngưỡng gần như không có tác dụng với mô hình cuối.** Trong nested CV, Macro-F1 chỉ tăng 0,0010, nhỏ hơn độ lệch chuẩn giữa các fold (0,0014). Giả thuyết H4b chưa được ủng hộ.
3. **Random Forest và Logistic Regression có kết quả CV tốt hơn mô hình cuối:** Macro-F1 0,668 và 0,654 so với 0,648. Chúng là đối chứng, không phải ứng viên.
4. **Một số biến thể có số CV nhỉnh hơn nhưng không được đưa vào:** chọn biến bằng mRMR với 10 khoảng (Macro-F1 0,650–0,652) và rời rạc hóa MDLP (0,648). Danh sách ứng viên đã cố định trước khi chạy chúng.
5. **M7 nhạy với cỡ phần học.** Khi chạy giao thức T1 chỉ trên các bài cũ thuộc tập huấn luyện, Macro-F1 gộp của M7 là 0,490 so với 0,640 của M6. Kết quả này là lý do có phân tích phụ cho M7, nên phân tích phụ đó không độc lập với dữ liệu.
6. **Tham số khóa học trên cả bài cũ và bài mới của tập huấn luyện**, nên T1 và T2 không tách biệt hoàn toàn về thời gian ở khâu chọn tham số.

Khi lập báo cáo này, chưa có mô hình nào được chấm trên tập kiểm thử ngẫu nhiên, T1 hay T2.

## 5. Tái lập

Toàn bộ chương trình, từ làm sạch dữ liệu đến sinh cấu hình khóa, đã được chạy lại trong một container mới trên bản sao của repo đã xóa kết quả. Mọi file kết quả và cấu hình trùng từng byte với bản đã lưu, trừ các file ghi thời gian và nhật ký của lần chạy khô. Các file đo thời gian của thí nghiệm tối ưu được giữ lại, không đo lại.
