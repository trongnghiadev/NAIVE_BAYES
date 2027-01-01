# Kiểm định thống kê và quy trình chấm tập kiểm thử

Phần này mô tả cách so sánh các mô hình trên tập kiểm thử và cách bảo đảm tập này chỉ được dùng một lần. Chưa có kết quả nào trên tập kiểm thử.

## 1. Kiểm định hoán vị theo cặp

Hai mô hình được chấm trên cùng các bài, nên dùng kiểm định theo cặp. Giả thuyết không: dự đoán của hai mô hình trên mỗi bài hoán đổi được cho nhau. Nếu giả thuyết đúng, đổi chỗ ngẫu nhiên từng cặp dự đoán không làm thay đổi phân phối của hiệu chỉ số. Với B = 10.000 lần hoán vị, p-value hai phía là:

$$p=\frac{1+\#\{b:\ |D_b|\ge|D|\}}{B+1}$$

D là hiệu quan sát được và D_b là hiệu sau lần hoán vị thứ b. Cộng 1 ở tử và mẫu vì dữ liệu quan sát cũng là một cách sắp xếp; p nhỏ nhất có thể là 1/10.001.

Hai chỉ số có cách tính nhanh riêng:

- **Log Loss** là trung bình trên từng bài. Đổi chỗ hai mô hình ở một bài chỉ đổi dấu hiệu mất mát của bài đó.
- **Macro-F1** không phải trung bình trên từng bài, nhưng chỉ phụ thuộc số lần đoán Popular trong mỗi lớp thật. Chỉ những bài hai mô hình đoán khác nhau mới có ảnh hưởng. Trong m bài như vậy của một lớp, số lần mô hình thứ nhất đoán Popular sau hoán vị theo phân phối nhị thức B(m, 1/2). Mỗi lần hoán vị chỉ cần sinh hai số ngẫu nhiên.

Hai cách tính được đối chiếu với liệt kê toàn bộ hoán vị trên bộ dữ liệu 8 và 10 bài.

## 2. Sáu cặp so sánh và hiệu chỉnh Holm

**Bảng 1. Họ giả thuyết được chỉ định trước**

| Cặp | Chỉ số | Câu hỏi |
|---|---|---|
| M3 và M1b | Macro-F1 | Yeo-Johnson có giúp Gaussian NB không? |
| M6 và M3 | Macro-F1 | Rời rạc hóa có tốt hơn Gaussian NB không? |
| M11 và M6, cùng 10 khoảng | Macro-F1 | Mô hình hỗn hợp có tốt hơn Categorical NB không? |
| M7 và M6 | Log Loss | Tối ưu α có giảm Log Loss không? |
| M10 và M7 | Log Loss | Temperature Scaling có tốt hơn tối ưu α không? |
| M9 và chính nó ở ngưỡng 0,5 | Macro-F1 | Tối ưu ngưỡng có tác dụng không? |

Ở cặp thứ hai, thứ tư và thứ năm, M6, M7 và M10 là bản 3 khoảng. Sáu p-value được hiệu chỉnh bằng phương pháp Holm: xếp tăng dần, nhân p thứ i với 6 − i + 1, giữ cho dãy không giảm và chặn ở 1. Một cặp được coi là khác biệt khi p sau hiệu chỉnh không vượt quá 0,05. Mọi so sánh khác trên tập kiểm thử chỉ có tính mô tả.

## 3. Khoảng tin cậy bootstrap

Khoảng tin cậy 95% lấy từ phân vị 2,5% và 97,5% của 1.000 lần lấy mẫu lại. Hai mô hình của một cặp dùng chung các lần rút. Khoảng tin cậy được báo cáo riêng, không hiệu chỉnh Holm, nên có thể không khớp hoàn toàn với kết luận của kiểm định.

Ở T1 và T2, mỗi lần rút lấy lại cả ngày đăng thay vì từng bài. Các bài cùng ngày có thể tương quan với nhau; coi chúng là độc lập có thể cho khoảng tin cậy quá hẹp. Khoảng tin cậy này chỉ phản ánh sai số lấy mẫu của phần chấm, không tính đến việc mô hình sẽ khác đi nếu học trên dữ liệu khác.

## 4. Mức sai loại I

Mô phỏng gồm 2.000 tập dữ liệu tổng hợp, mỗi tập 2.000 bài và hai mô hình ngang nhau: cùng thấy một tín hiệu, cộng nhiễu độc lập cùng phân phối. Mỗi kiểm định dùng 999 lần hoán vị. Ở mức ý nghĩa 5%, tỷ lệ bác bỏ sai phải gần 5%.

**Bảng 2. Tỷ lệ bác bỏ khi hai mô hình ngang nhau**

| Chỉ số | Tỷ lệ bác bỏ | Sai số chuẩn của mô phỏng |
|---|---:|---:|
| Macro-F1 | 5,65% | 0,49% |
| Log Loss | 5,90% | 0,49% |

Hai tỷ lệ cao hơn 5% lần lượt 1,3 và 1,8 sai số chuẩn. Mô phỏng này chưa cho thấy mức sai loại I lệch khỏi 5%, nhưng cũng không loại trừ được một độ lệch nhỏ.

## 5. Ba giao thức chấm

**Bảng 3. Học và chấm**

| Giao thức | Học trên | Chấm trên | Mô hình |
|---|---|---|---|
| Test ngẫu nhiên | Toàn bộ tập huấn luyện | Tập kiểm thử | M0–M13 và các bản 10 khoảng |
| T1 | Khối 1 đến k của phần bài cũ | Khối k + 1, với k = 1 đến 5 | M1, M3, M6, M7, M10, M12, M9 |
| T2 | Toàn bộ bài cũ | Bài mới | Như T1 |

**Số chính của T1** là chỉ số tính trên dự đoán gộp của cả năm cửa sổ, với khoảng tin cậy theo khối ngày. Trung bình và độ lệch chuẩn giữa năm cửa sổ là số phụ. Lựa chọn này được ghi trong cấu hình trước khi khóa.

T1 chia phần bài cũ thành sáu khối liên tiếp gần bằng nhau, không tách các bài cùng ngày. Phần học luôn gồm các bài đăng trước phần chấm.

Mô hình được học lại trên phần học của từng giao thức; α, T và τ giữ nguyên giá trị đã khóa. Các giá trị này được ước lượng trên tập huấn luyện ngẫu nhiên, vốn chứa cả bài cũ lẫn bài mới, nên **T1 và T2 không hoàn toàn tách biệt về thời gian ở khâu chọn tham số**. Phân tích phụ, cũng chỉ định trước, học lại T trong phần học của mỗi giao thức cho M9 và M10 để kiểm tra ảnh hưởng của T; τ và cấu trúc mô hình vẫn giữ nguyên.

Phân tích phụ thứ hai dành cho M7. Giá trị α của M7 rất lớn (khoảng 9.700) và được chọn bằng kiểm định chéo 5 fold trên tập huấn luyện 31.714 bài; tác động làm trơn phụ thuộc tỷ số giữa α và số bài. Ở khối đầu của T1, phần học nhỏ hơn nhiều nên cùng α đó làm trơn quá mức. Hiện tượng này đã thấy trước khi khóa, khi chạy giao thức T1 chỉ trên các bài cũ thuộc tập huấn luyện. Bản chính vẫn giữ α đã khóa; bản phụ dùng α nhân với tỷ số giữa số bài phần học và 31.714.

Ngoài ra, phần bài cũ chứa 6.365 bài của tập kiểm thử ngẫu nhiên, nên kết quả T1 không độc lập với kết quả test.

Phân tích lỗi cũng được định trước: theo chủ đề, theo ngày đăng, theo vùng 1.200–1.600 lượt chia sẻ quanh ngưỡng gán nhãn, và các bài mô hình tin từ 80% trở lên nhưng đoán sai.

## 6. Khóa cấu hình và chấm một lần

Mọi tham số nằm trong một file cấu hình do chương trình sinh từ tập huấn luyện theo quy tắc đã đặt trước. Chương trình chấm chỉ chạy khi:

1. Repo đã có tag khóa cấu hình.
2. SHA-256 của toàn bộ mã nguồn, cấu hình và file môi trường trùng với bản kê lập lúc khóa.
3. Các phần được chấm đúng thứ tự test, T1, T2 và phần đang yêu cầu chưa được chấm.

Dự đoán của từng bài được ghi ra file trước khi tính bất kỳ chỉ số nào, và mọi chỉ số tính từ file đó. Nếu lỗi xảy ra sau bước này, lần chạy sau dùng lại đúng file dự đoán, không học lại. Nếu lỗi xảy ra trước, muốn chạy lại phải ghi lý do. Mọi lần chạy, kể cả lần lỗi, được ghi vào một nhật ký chỉ thêm, không sửa.

Nếu sau khi khóa mới phát hiện lỗi trong mã, tag và bản kê gốc được giữ nguyên. Chỉ sửa đúng chỗ lỗi, lập bản kê thứ hai kèm lý do và gắn tag thứ hai; chương trình từ chối nếu file cấu hình bị đổi. Sai lệch này phải được ghi trong báo cáo.

Các biện pháp này chống sai sót, không chống cố ý gian lận: người có quyền sửa file vẫn có thể xóa nhật ký. Bằng chứng độc lập là lịch sử git, với tag khóa có trước commit kết quả.

Chương trình đã chạy khô trọn vẹn trên tập huấn luyện, dùng fold 5 làm tập kiểm thử giả. Số liệu của lần chạy khô không được dùng làm kết quả, vì tham số đã học trên cả fold 5.
