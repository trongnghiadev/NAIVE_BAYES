# Ổn định số của tích trực tiếp và Log-Sum-Exp

## 1. Cách đo

Hai cách tính nhận cùng tham số đã học và cùng thừa số P(x_i|c). Các thừa số (hoặc log của chúng) được tính ở float64 rồi ép về kiểu số đang xét, nên kết quả không gồm sai số của việc ước lượng tham số ở float32. Phần lớn khác biệt đến từ bước gộp 58 thừa số. Riêng với mật độ chuẩn, một số thừa số đã bằng 0 ngay khi tính hoặc khi ép kiểu, trước bước nhân; số bài này được nêu riêng ở Bảng 2.

Một bài được tính là **bị underflow** khi ít nhất một lớp có tích bằng 0 trong khi điểm log của lớp đó hữu hạn, nghĩa là giá trị đúng khác 0. Trường hợp cả hai lớp bằng 0 được đếm riêng, vì khi đó phép chuẩn hóa cho NaN và không có quyết định. Để vẫn gán được nhãn, các bài này theo quy ước chung là chọn Popular khi hai điểm bằng nhau.

Một tích khác 0 vẫn có thể mất độ chính xác. Khi nhỏ hơn số chuẩn nhỏ nhất của kiểu (khoảng 1,2×10⁻³⁸ với float32 và 2,2×10⁻³⁰⁸ với float64), nó được lưu ở dạng **dưới chuẩn** và chỉ còn một phần chữ số có nghĩa. Vì vậy báo cáo đếm thêm số bài có ít nhất một lớp bằng 0 hoặc dưới chuẩn.

Thí nghiệm N1 dùng dự đoán ngoài fold của 31.714 bài huấn luyện với bốn mô hình: M1, M3, M6 với 3 khoảng (nhánh Categorical được chọn) và M6 với 10 khoảng. Thí nghiệm N2 dùng dữ liệu tổng hợp để tách riêng ảnh hưởng của số đặc trưng.

## 2. N1: dữ liệu thực

**Bảng 1. Underflow của tích trực tiếp, gộp 5 fold (% số bài)**

| Mô hình | float64: ít nhất một lớp | float64: cả hai lớp | float32: ít nhất một lớp | float32: cả hai lớp |
|---|---:|---:|---:|---:|
| M1 | 0,16 | 0,12 | 100 | 100 |
| M3 | 0 | 0 | 4,09 | 3,63 |
| M6, 3 khoảng | 0 | 0 | 0 | 0 |
| M6, 10 khoảng | 0 | 0 | 0,32 | 0 |

**Bảng 1b. Số bài có ít nhất một lớp bằng 0 hoặc dưới chuẩn, gộp 5 fold**

| Mô hình | float64 | float32 |
|---|---:|---:|
| M1 | 55 (0,17%) | 31.714 (100%) |
| M3 | 0 | 2.556 (8,1%) |
| M6, 3 khoảng | 0 | 0 |
| M6, 10 khoảng | 0 | 26.226 (82,7%) |

Tính cả vùng dưới chuẩn, M6 với 10 khoảng ở float32 không còn là trường hợp hiếm: chỉ 0,32% số bài có tích bằng 0, nhưng 82,7% có tích đã mất một phần chữ số.

Log-Sum-Exp cho kết quả hữu hạn ở mọi bài, cả bốn mô hình và cả hai kiểu số.

![Phân bố điểm log](../results/on_dinh_so/n1_diem_log.png)

**Hình 1. Phân bố của log tích (lớp có giá trị nhỏ hơn) và mức về 0 của hai kiểu số.** Trung vị của M1 là −258,6: nhỏ hơn mức −104,0 của float32 nhưng còn cách xa mức −745,1 của float64. M6 với 3 khoảng có giá trị nhỏ nhất là −60,1 nên không bị underflow ở kiểu số nào.

M1 bị ảnh hưởng nặng nhất vì mật độ chuẩn phụ thuộc đơn vị đo. Biến có giá trị hàng trăm nghìn có phương sai rất lớn nên mật độ rất nhỏ. M3 chuẩn hóa các biến nên không còn hiện tượng này.

### Ba trường hợp xác suất bằng 0

Ba hiện tượng sau đều có thể cho ra số 0 nhưng có nguyên nhân khác nhau.

**Bảng 2. Số bài của từng trường hợp trong 31.714 bài**

| Trường hợp | M1, float64 | M1, float32 | M3, float32 | M6 10 khoảng, float32 |
|---|---:|---:|---:|---:|
| Tích bị underflow, giá trị đúng khác 0 | 51 | 31.714 | 1.298 | 103 |
| – trong đó đã có một thừa số bằng 0 trước khi nhân | 21 | 184 | 3 | 0 |
| Hậu nghiệm của một lớp thật sự nhỏ hơn mức biểu diễn | 11 | 100 | 0 | 0 |
| Mô hình gán xác suất 0 | 0 | 0 | 0 | 0 |

- **Tích bị underflow** là lỗi của cách tính và có hai nguồn. Nguồn thứ nhất là bước nhân: từng thừa số còn khác 0 nhưng tích quá nhỏ. Nguồn thứ hai là một mật độ đã về 0 trước khi nhân, chiếm 21 trong 51 bài của M1 ở float64. Tính thẳng log mật độ rồi dùng Log-Sum-Exp loại bỏ hoàn toàn trường hợp này.
- **Hậu nghiệm quá nhỏ** là kết quả đúng của mô hình: mô hình quá chắc chắn. Log-Sum-Exp không làm xác suất này khác 0, nhưng giữ được log của nó, nên Log Loss vẫn tính được mà không cần chặn.
- **Xác suất 0 do mô hình** chỉ xuất hiện khi không làm trơn. Với α = 0, equal-width 10 khoảng có 510 ô tần suất bằng 0 trên cả 5 fold; 90 bài nhận xác suất 0 ở ít nhất một lớp, trong đó 21 bài ở cả hai lớp. Tính chính xác hơn không giải quyết được trường hợp này, chỉ làm trơn mới giải quyết được. Equal-frequency 10 khoảng không có ô nào bằng 0.

### Sai số so với tham chiếu

**Bảng 3. Sai lệch của P(Popular|x) so với mpmath 50 chữ số, 500 bài lấy mẫu từ fold thứ nhất**

| Mô hình | Kiểu số | Tích: NaN | Tích: lớn nhất | Tích: trung vị | Log-Sum-Exp: lớn nhất | Log-Sum-Exp: trung vị |
|---|---|---:|---:|---:|---:|---:|
| M1 | float64 | 2 | 5,9×10⁻¹⁵ | 8,3×10⁻¹⁷ | 4,9×10⁻¹⁴ | 6,4×10⁻¹⁵ |
| M1 | float32 | 500 | – | – | 2,7×10⁻⁵ | 3,3×10⁻⁶ |
| M3 | float64 | 0 | 8,9×10⁻¹⁶ | 5,6×10⁻¹⁷ | 1,4×10⁻¹⁴ | 3,9×10⁻¹⁶ |
| M3 | float32 | 17 | 2,5×10⁻⁶ | 1,8×10⁻⁸ | 6,1×10⁻⁶ | 2,0×10⁻⁷ |
| M6, 3 khoảng | float64 | 0 | 3,3×10⁻¹⁶ | 5,6×10⁻¹⁷ | 1,4×10⁻¹⁴ | 2,5×10⁻¹⁵ |
| M6, 3 khoảng | float32 | 0 | 3,1×10⁻⁷ | 3,8×10⁻⁸ | 4,8×10⁻⁶ | 4,7×10⁻⁷ |
| M6, 10 khoảng | float64 | 0 | 5,6×10⁻¹⁶ | 4,2×10⁻¹⁷ | 2,2×10⁻¹⁴ | 2,5×10⁻¹⁵ |
| M6, 10 khoảng | float32 | 0 | 3,1×10⁻² | 1,1×10⁻⁷ | 7,6×10⁻⁶ | 6,4×10⁻⁷ |

**Khi tích của cả hai lớp không bằng 0 và không dưới chuẩn, tích trực tiếp chính xác hơn Log-Sum-Exp**, thường khoảng một bậc độ lớn. Trên các bài lấy mẫu thỏa điều kiện này, sai số lớn nhất ở float32 của tích và của Log-Sum-Exp là 1,6×10⁻⁷ và 6,0×10⁻⁶ với M6 dùng 10 khoảng (92 bài), 3,3×10⁻⁷ và 6,1×10⁻⁶ với M3 (456 bài). Lý do là sai số tương đối của một tích chỉ tăng theo số thừa số, còn trong miền log, sai số tuyệt đối của s_c tỷ lệ với |s_c| (từ vài chục đến vài trăm) và trở thành sai số tương đối của xác suất sau khi lấy hàm mũ. Cả hai mức đều quá nhỏ để có ý nghĩa thực tế ở float64.

Khi có tích dưới chuẩn thì kết luận này không còn đúng. M6 với 10 khoảng ở float32 không có bài nào mất cả hai lớp, nhưng xác suất lệch tới 0,031, trong khi Log-Sum-Exp chỉ lệch 7,6×10⁻⁶. Kết quả sai này không kèm NaN nên khó phát hiện hơn.

### Ảnh hưởng đến nhãn

**Bảng 4. Số bài có nhãn khác với Log-Sum-Exp ở float64**

| Mô hình | Cách tính | Không có quyết định | Nhãn khác | Macro-F1, gộp 5 fold |
|---|---|---:|---:|---:|
| M1 | Tích, float32 | 31.714 | 25.452 | 0,3479 |
| M1 | Tích, float64 | 38 | 7 | 0,4953 |
| M1 | Log-Sum-Exp, cả hai kiểu số | 0 | 0 | 0,4951 |
| M3 | Tích, float32 | 1.151 | 82 | 0,6178 |
| M3 | Tích, float64; Log-Sum-Exp, cả hai kiểu số | 0 | 0 | 0,6185 |
| M6, 3 khoảng | Mọi cách | 0 | 0 | 0,6406 |
| M6, 10 khoảng | Tích, float32 | 0 | 3 | 0,6468 |
| M6, 10 khoảng | Tích, float64; Log-Sum-Exp, cả hai kiểu số | 0 | 0 | 0,6468 |

Log-Sum-Exp không phải là cách cải thiện khả năng phân loại. Trên cả bốn mô hình và hai kiểu số, khi tích của cả hai lớp không bằng 0 và không dưới chuẩn thì hai cách cho cùng nhãn ở mọi bài. Chỉ "không bằng 0" là chưa đủ: ở float32, 3 bài của M6 với 10 khoảng đổi nhãn dù không tích nào về 0 ở cả hai lớp, và M3 có 1 bài như vậy. Khi cả hai lớp bằng 0, tích trực tiếp mất hết thông tin và nhãn được quyết định bởi quy ước xử lý hòa. Với M1 ở float64, quy ước này tình cờ cho Macro-F1 cao hơn 0,0002; đó không phải ưu điểm của tích trực tiếp. Với M1 ở float32, mọi bài đều được đoán là Popular và Macro-F1 bằng đúng mức của mô hình đoán lớp đa số.

## 3. N2: số đặc trưng tăng dần

Dữ liệu tổng hợp có hai lớp cân bằng, d đặc trưng độc lập, phân phối N(0; 1) ở lớp 0 và N(2/√d; 1) ở lớp 1. Khoảng cách giữa hai tâm luôn bằng 2, nên độ khó của bài toán không đổi theo d và bộ phân lớp tối ưu luôn đúng 84,1%. Mỗi giá trị d được lặp 20 lần, mỗi lần 1.000 mẫu, với seed cố định.

Tỷ lệ underflow có thể tính trước. Ở lớp đúng, log tích bằng log(1/2) − (d/2) log(2π) − Q/2 với Q có phân phối khi-bình-phương d bậc tự do, nên xác suất tích bằng 0 suy ra trực tiếp từ phân phối này.

![Tỷ lệ underflow theo d](../results/on_dinh_so/n2_underflow.png)

**Hình 2. Tỷ lệ mẫu có tích của lớp đúng bằng 0, lý thuyết và thực nghiệm.**

**Bảng 5. Thực nghiệm và lý thuyết ở sáu giá trị d (tích của lớp đúng bằng 0, %)**

| d | float32: đo | float32: lý thuyết | float64: đo | float64: lý thuyết | Đúng nhãn: tích, float32 | Đúng nhãn: tích, float64 | Đúng nhãn: Log-Sum-Exp, float64 |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 58 | 0,04 | 0,05 | 0 | 0 | 84,2 | 84,2 | 84,2 |
| 100 | 100 | 100 | 0 | 0 | 50,2 | 84,2 | 84,2 |
| 200 | 100 | 100 | 0 | 0 | 49,9 | 83,8 | 83,8 |
| 500 | 100 | 100 | 1,78 | 1,63 | 49,8 | 84,0 | 84,5 |
| 1.000 | 100 | 100 | 100 | 100 | 50,1 | 50,1 | 84,3 |
| 5.000 | 100 | 100 | 100 | 100 | 50,0 | 50,0 | 83,8 |

Underflow xuất hiện đột ngột chứ không tăng dần. Mỗi đặc trưng đóng góp trung bình −1,419 vào log tích, nên tích chạm mức về 0 ở khoảng 73 đặc trưng với float32 và 525 đặc trưng với float64. Thực nghiệm khớp: ở d = 525, 50,2% số mẫu bị underflow. Hai mốc này phụ thuộc phân phối của dữ liệu. Trên dữ liệu thực, mức đóng góp trung bình (lớp có tích nhỏ hơn) là −4,57 với M1, −1,21 với M3 và −0,85 với M6 dùng 3 khoảng.

Log-Sum-Exp không bị ảnh hưởng ở mọi d, nhưng sai số vẫn tăng theo |s_c|. Ở float32, sai số xác suất lớn nhất trên 100 mẫu tăng từ 1,1×10⁻⁵ khi d = 58 lên 5,9×10⁻³ khi d = 5.000. Ở float64, mức tương ứng là 1,3×10⁻¹⁴ và 1,0×10⁻¹¹.

## 4. Trả lời RQ2

Giả thuyết H2 được ủng hộ ở phần underflow: miền log loại bỏ hoàn toàn hiện tượng này, và lợi ích tăng khi số đặc trưng tăng hoặc khi chuyển từ float64 sang float32. Ở float32, lợi ích còn gồm cả các tích dưới chuẩn: M6 với 10 khoảng có 82,7% số bài thuộc diện này, dù chỉ 0,32% có tích bằng 0. Ba giới hạn cần nêu kèm:

- Với 58 đặc trưng ở float64, underflow hiếm: 0,16% số bài của M1 và không có ở ba mô hình còn lại. Nhánh Categorical được chọn (3 khoảng) không có tích nào bằng 0 hoặc dưới chuẩn, ngay cả ở float32. Ở cấu hình này, Log-Sum-Exp là biện pháp an toàn chứ không tạo ra khác biệt về kết quả.
- Miền log không giảm sai số làm tròn. Khi tích không bằng 0 và không dưới chuẩn, tích trực tiếp chính xác hơn.
- Lợi ích là ổn định phép tính, không phải tăng độ chính xác phân loại.

Nguồn số liệu: `results/on_dinh_so/`, sinh bằng `src/run_stability.py`.
