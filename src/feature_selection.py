"""Lựa chọn đặc trưng bằng Mutual Information và mRMR trên mã đã rời rạc hóa (đề cương 4.5, mã M8).

I(X;Y) = tổng p(x,y) log[p(x,y) / (p(x) p(y))], đơn vị nat, ước lượng bằng tần suất. Mọi phép đếm chỉ
dùng phần học được đưa vào, nên khi chạy trong chay_cv, mỗi fold tự chọn đặc trưng của mình.
"""

import numpy as np
from scipy.special import xlogy

from categorical_nb import QuyTrinhPhanLoai
from discretization import RoiRac

CACH_CHON = ("mi", "mrmr")


def mi_tu_bang_dem(C):
    """Mutual Information (nat) từ bảng đếm chéo C; ô bằng 0 đóng góp 0."""
    P = np.asarray(C, dtype=np.float64)
    P = P / P.sum()
    tich = P.sum(axis=1, keepdims=True) * P.sum(axis=0, keepdims=True)
    return max(0.0, float(xlogy(P, np.divide(P, tich, out=np.ones_like(P), where=P > 0)).sum()))


def mi_voi_nhan(M, k, y):
    """I(X_i; Y) của từng cột mã; k là danh sách K_i."""
    M, y = np.asarray(M), np.asarray(y)
    return np.array([mi_tu_bang_dem(np.bincount(M[:, i] * 2 + y, minlength=2 * ki).reshape(ki, 2))
                     for i, ki in enumerate(k)])


def mi_giua_bien(M, k):
    """Ma trận d x d của I(X_i; X_j). Bảng đếm chéo của mọi cặp nằm trong tích B^T B, B là mã one-hot."""
    M, dau = np.asarray(M), np.concatenate([[0], np.cumsum(k)])
    B = np.zeros((len(M), dau[-1]))
    B[np.arange(len(M))[:, None], M + dau[:-1]] = 1
    C, d = B.T @ B, len(k)
    ra = np.zeros((d, d))
    for i in range(d):
        for j in range(i, d):
            ra[i, j] = ra[j, i] = mi_tu_bang_dem(C[dau[i]:dau[i + 1], dau[j]:dau[j + 1]])
    return ra


def thu_tu_mrmr(lien_quan, trung_lap):
    """Thứ tự chọn tham lam: mỗi bước lấy biến có I(X;Y) trừ trung bình I(X; biến đã chọn) lớn nhất."""
    d = len(lien_quan)
    chon, tong = [int(np.argmax(lien_quan))], np.zeros(d)
    while len(chon) < d:
        tong += trung_lap[chon[-1]]
        diem = lien_quan - tong / len(chon)
        diem[chon] = -np.inf
        chon.append(int(np.argmax(diem)))
    return np.array(chon)


def xep_hang(X, y, kieu, so_khoang, cach="mi"):
    """Tên các biến của X, từ nên chọn trước đến nên chọn sau. Hòa thì giữ thứ tự cột."""
    if cach not in CACH_CHON:
        raise ValueError(f"cach phải là một trong {CACH_CHON}")
    r = RoiRac(kieu, so_khoang)
    M = r.fit_transform(X)
    lq = mi_voi_nhan(M, r.k_, y)
    thu_tu = np.argsort(-lq, kind="stable") if cach == "mi" else thu_tu_mrmr(lq, mi_giua_bien(M, r.k_))
    return list(X.columns[thu_tu])


class QuyTrinhChonBien:
    """Chọn k biến đầu bảng rồi chạy Categorical NB trên các biến đó, tất cả học từ cùng phần học."""

    def __init__(self, k, kieu, so_khoang, alpha=1.0, cach="mi"):
        self.k, self.cach, self.ch = k, cach, (kieu, so_khoang, alpha)

    def fit(self, X, y):
        chon = set(xep_hang(X, y, *self.ch[:2], self.cach)[:self.k])
        self.cot_ = [c for c in X if c in chon]  # giữ thứ tự cột gốc
        self.nen_ = QuyTrinhPhanLoai(*self.ch).fit(X[self.cot_], y)
        return self

    def log_xac_suat(self, X):
        return self.nen_.log_xac_suat(X[self.cot_])
