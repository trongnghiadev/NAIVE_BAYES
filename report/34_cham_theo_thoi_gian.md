# Chấm ba phương án cải tiến trên T1 và T2

Phân tích bổ sung. Ba phương án, mã mô hình và mức "chưa chắc" giữ đúng như đã khóa ở `report/31` mục 7; không sửa gì sau khi xem kết quả ở `report/33`.

## 1. Kế hoạch, ghi trước khi chấm

**Cách chấm** giống `run_final.py`. T1: bài cũ chia sáu khối theo thời gian, học các khối trước rồi chấm khối kế tiếp (năm cửa sổ). T2: học toàn bộ bài cũ, chấm 7.951 bài mới nhất. Mỗi lần học lại từ đầu, kể cả chọn biến và hệ số T.

**Đối chứng chính:** mô hình cuối M9 học lại T trong từng cửa sổ (`M9_hoc_lai_T`), để hai bên cùng điều kiện. Đối chứng phụ: M9 đã khóa, Logistic Regression (M12), và Random Forest (M13, tham số đã khóa, lần đầu chấm trên T1 và T2).

**Tiêu chí:** Log Loss gộp thấp hơn đối chứng chính, với khoảng tin cậy bootstrap theo ngày đăng nằm hoàn toàn dưới 0. Có 3 phương án và 2 tập nên dùng mức 1 − 0,05/6 cho mỗi khoảng. Macro-F1 và các đối chứng khác chỉ báo cáo kèm khoảng 95%.

**Điều phải nói rõ:** T1 và T2 chia lại chính 39.643 bài, nên khoảng 80% bài của chúng nằm trong tập huấn luyện đã dùng để thiết kế ba phương án. Mô hình không học từ bài tương lai, nhưng việc *chọn* phương án đã nhìn thấy nhiều bài đó. Vì vậy kết quả ở đây yếu hơn một phép thử trên dữ liệu hoàn toàn mới. Để kiểm tra, mọi chỉ số được tính thêm riêng trên những bài thuộc tập kiểm tra ngẫu nhiên, là các bài chưa dùng khi phát triển.

Chấm một lần bằng `src/run_final_improvement_time.py`. Kết quả nào cũng được báo cáo.
