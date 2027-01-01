"""Chọn ngưỡng quyết định tau tối đa hóa Macro-F1 (đề cương 5.1, mã M9).

Nhãn dự đoán: Popular khi P(1|x) >= tau. Macro-F1 theo tau là hàm bậc thang: chỉ đổi giá trị khi tau
đi qua một xác suất có trong dữ liệu, nên không dùng Brent mà quét mọi bậc sau khi sắp xếp, O(n log n).

Quy ước cố định trước:
* Ngưỡng nằm giữa hai xác suất khác nhau kề nhau. tau = 0 là đoán toàn Popular; ngưỡng lớn hơn mọi xác
  suất (1, hoặc số ngay trên 1 nếu có xác suất bằng 1) là đoán toàn Unpopular.
* Macro-F1 bằng nhau thì lấy ngưỡng gần 0,5 nhất; vẫn bằng nhau thì lấy ngưỡng nhỏ hơn.
"""

from dataclasses import dataclass

import numpy as np

from evaluation import chi_so, f1, ma_tran_nham_lan, ti_so

DUNG_SAI = 1e-12  # hai Macro-F1 (hoặc hai khoảng cách tới 0,5) lệch dưới mức này là làm tròn, coi là bằng


@dataclass
class KetQuaNguong:
    tau: float
    macro_f1: float


def quet_nguong(p, y):
    """(mảng tau, mảng Macro-F1) của mọi cách cắt khác nhau, tau tăng dần.

    Các bài cùng xác suất luôn ở cùng một phía nên được cộng theo nhóm. Với m xác suất khác nhau có
    m + 1 cách cắt: k nhóm nhỏ nhất bị đoán Unpopular, k = 0..m.
    """
    p, y = np.asarray(p, dtype=np.float64), np.asarray(y)
    if p.ndim != 1 or p.shape != y.shape or len(p) == 0 or not np.isin(y, (0, 1)).all():
        raise ValueError("Cần p và y (0/1) cùng độ dài, khác rỗng")
    if not ((p >= 0) & (p <= 1)).all():
        raise ValueError("Xác suất phải nằm trong [0, 1]")
    v, nhom = np.unique(p, return_inverse=True)  # np.unique đã sắp xếp
    so_1, so_bai = np.bincount(nhom, weights=y, minlength=len(v)), np.bincount(nhom, minlength=len(v))
    fn = np.concatenate([[0], np.cumsum(so_1)])            # Popular nằm dưới ngưỡng
    tn = np.concatenate([[0], np.cumsum(so_bai - so_1)])   # Unpopular nằm dưới ngưỡng
    tp, fp = fn[-1] - fn, tn[-1] - tn
    # Mẫu số bằng 0 chỉ khi lớp đó không có bài nào và cũng không được đoán: F1 quy ước bằng 0
    f = [2 * a / np.maximum(2 * a + fp + fn, 1) for a in (tp, tn)]
    giua = v[:-1] / 2 + v[1:] / 2
    giua = np.where(giua > v[:-1], giua, v[1:])  # hai số kề nhau trong float64: trung bình có thể bằng số dưới
    tren = 1.0 if v[-1] < 1 else np.nextafter(1.0, 2.0)
    return np.concatenate([[0.0], giua, [tren]]), (f[0] + f[1]) / 2


def tim_nguong(p, y):
    """Ngưỡng tốt nhất theo quy ước hòa ở đầu file. Kết quả LẠC QUAN nếu chấm lại trên chính p, y này."""
    tau, m = quet_nguong(p, y)
    chon = np.flatnonzero(m >= m.max() - DUNG_SAI)
    cach = np.abs(tau[chon] - 0.5)
    i = chon[np.flatnonzero(cach <= cach.min() + DUNG_SAI)[0]]  # tau tăng dần nên phần tử đầu là nhỏ nhất
    return KetQuaNguong(float(tau[i]), float(m[i]))


def chi_so_nguong(y, log_p, tau):
    """Mọi chỉ số với nhãn P(1|x) >= tau. Chỉ số xác suất không phụ thuộc tau."""
    y = np.asarray(y)
    ra = chi_so(y, log_p)
    tp, fp, fn, tn = ma_tran_nham_lan(y, np.exp(np.asarray(log_p)[:, 1]) >= tau)
    return ra | {"accuracy": (tp + tn) / len(y), "precision": ti_so(tp, tp + fp), "recall": ti_so(tp, tp + fn),
                 "macro_f1": (f1(tp, fp, fn) + f1(tn, fn, fp)) / 2, "f1_popular": f1(tp, fp, fn),
                 "tp": tp, "fp": fp, "fn": fn, "tn": tn}
