# Ngày 24: Kiểm tra tái lập

**Kết luận:** tải repo về thư mục mới, dựng lại môi trường và chạy lại các thí nghiệm trên tập huấn luyện cho kết quả giống hệt bản trên GitHub. Chỉ thời gian chạy và thông tin đo máy khác đi.

## Cách làm

1. Tải repo từ GitHub ở commit `0a4129e`. Đặt bộ dữ liệu cạnh repo như README, SHA-256 của CSV khớp.
2. Dựng image mới với `--no-cache`, đổi tên image để không dùng nhầm image cũ.
3. Xóa 9 thư mục kết quả trong bản tải về: `chia_du_lieu`, `eda`, `dac_trung`, `gaussian`, `categorical`, `doi_chung`, `on_dinh_so`, `nested`, `bo_tro`. Các thư mục còn lại được ghi đè khi chạy.
4. Chạy lần lượt các script theo README, rồi chạy toàn bộ kiểm tra tự động.
5. So từng file với bản trên GitHub bằng git.

## Kết quả

| Mục | Kết quả |
|---|---|
| Dựng image | Thành công |
| 21 lệnh chạy script | Không lệnh nào lỗi |
| Kiểm tra tự động | 678 đạt, 2 bỏ qua |
| Chỉ số, dự đoán, tham số, hình | Trùng với GitHub |
| File có nội dung khác | 12 file trong `results/`, liệt kê dưới đây |

Hai kiểm tra bỏ qua là phần đối chiếu với bản thăm dò. Bản này không có trong repo, và README đã ghi trước điều đó.

Phần khác nhau:

- 10 file thời gian (`thoi_gian.csv`, `mo_ta_va_thoi_gian.csv`, `o1_nhiet_do_thoi_gian.csv`): chỉ khác các cột số giây.
- `results/chay_kho/nhat_ky_chay.jsonl`: chỉ khác giờ chạy.
- `results/hieu_chinh/o1_cau_hinh_may.csv`: khác mức tải máy và cột số container đang chạy.

## Giới hạn

- Chấm tập kiểm tra, T1 và T2 **không** được chạy lại, vì quy trình chỉ cho chấm một lần. Chương trình chấm được chạy thử trên tập huấn luyện. Bảng, hình và demo được tính lại từ dự đoán đã lưu và trùng với bản cũ.
- Thời gian của từng phương pháp tối ưu không được đo lại (`BO_DO_THOI_GIAN=1`).
- Lần chạy này dùng cùng một máy. Trên bộ xử lý khác, chữ số cuối có thể khác.
