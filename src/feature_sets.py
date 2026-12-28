"""Ba bộ đặc trưng FS0, FS1, FS2 (đề cương 3.2, 3.5).

* FS0: 58 đặc trưng gốc.
* FS1 = FS0 + has_content + ba cờ mã âm am_kw_*. Giá trị gốc giữ nguyên; cờ là "mã riêng".
* FS2 = FS1, bỏ is_weekend, bỏ một biến trong mỗi cặp trùng, gộp 6 cột chủ đề thành chu_de
  (7 nhóm, có "khác") và 7 cột ngày đăng thành ngay_dang (7 nhóm).

tao_bo tính riêng từng bài, không ước lượng gì từ dữ liệu, nên áp dụng trước khi chia fold không
gây rò rỉ. Danh sách biến bỏ đi (BIEN_TRUNG) là hằng số, chọn từ tương quan trên train và không
dùng nhãn; chon_bien_trung cho thấy phần học của cả 5 fold đều dẫn tới đúng danh sách này.
"""

import numpy as np

from data import COT_KW_CO_AM

CHU_DE = ["lifestyle", "entertainment", "bus", "socmed", "tech", "world"]  # mã 1-6; 0 là "khác"
NGAY = ["monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday"]  # mã 0-6
COT_CHU_DE = [f"data_channel_is_{c}" for c in CHU_DE]
COT_NGAY = [f"weekday_is_{n}" for n in NGAY]
SO_NHOM = {"chu_de": len(CHU_DE) + 1, "ngay_dang": len(NGAY)}  # biến danh nghĩa -> K theo định nghĩa
CO_MA_AM = {c: f"am_{c}" for c in COT_KW_CO_AM}

NGUONG_TRUNG = 0.9
# Ba cặp có |r| > 0,9 (đề cương 3.2): biến bỏ -> biến giữ. Quy tắc: chon_bien_trung.
BIEN_TRUNG = {
    "n_non_stop_words": "average_token_length",
    "n_non_stop_unique_tokens": "n_unique_tokens",
    "kw_avg_min": "kw_max_min",
}


def chon_bien_trung(X):
    """Áp dụng quy tắc chọn biến trùng lên 58 đặc trưng gốc, trả về {biến bỏ: biến giữ}.

    Lấy các cặp có |r| Pearson > 0,9; trong mỗi cặp bỏ biến có trung bình |r| với các đặc trưng
    khác lớn hơn, tức là biến lặp thông tin của phần còn lại nhiều hơn. Không dùng nhãn.
    """
    r = X.corr().abs().to_numpy(copy=True)
    np.fill_diagonal(r, 0)
    tb = r.sum(axis=0) / (r.shape[1] - 1)
    ket_qua = {}
    for i, j in zip(*np.nonzero(np.triu(r > NGUONG_TRUNG))):
        bo, giu = (i, j) if tb[i] > tb[j] else (j, i)
        ket_qua[X.columns[bo]] = X.columns[giu]
    return ket_qua


def ma_nhom(X, cot):
    """Vị trí (từ 1) của cột bằng 1 trong nhóm 0/1; 0 nếu cả hàng bằng 0. Hai cột cùng bằng 1 là lỗi."""
    v = X[cot].to_numpy()
    if not np.isin(v, (0, 1)).all() or (v.sum(axis=1) > 1).any():
        raise ValueError(f"Các cột không loại trừ nhau: {cot}")
    return (v @ np.arange(1, len(cot) + 1)).astype(int)


def tao_bo(X, bo="FS0"):
    """Trả về bảng đặc trưng của bộ FS0, FS1 hoặc FS2 từ 58 đặc trưng gốc."""
    if bo not in ("FS0", "FS1", "FS2"):
        raise ValueError(f"Bộ đặc trưng không hợp lệ: {bo!r}")
    if bo == "FS0":
        return X.copy()
    ra = X.assign(has_content=(X["n_tokens_content"] > 0).astype(int),
                  **{co: (X[c] < 0).astype(int) for c, co in CO_MA_AM.items()})
    if bo == "FS1":
        return ra
    ngay = ma_nhom(X, COT_NGAY)
    if (ngay == 0).any():
        raise ValueError("Có bài không có ngày đăng")
    if (X["is_weekend"] != (ngay >= 6)).any():
        raise ValueError("is_weekend không trùng Thứ Bảy + Chủ nhật, không được bỏ")
    ra = ra.drop(columns=["is_weekend", *BIEN_TRUNG, *COT_CHU_DE, *COT_NGAY])
    return ra.assign(chu_de=ma_nhom(X, COT_CHU_DE), ngay_dang=ngay - 1)
