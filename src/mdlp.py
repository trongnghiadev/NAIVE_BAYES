"""Rời rạc hóa có giám sát theo entropy với tiêu chuẩn dừng MDLP của Fayyad và Irani (đề cương 3.5, mã E1).

Trên một đoạn S gồm N bài, chọn điểm cắt làm entropy có trọng số của nhãn nhỏ nhất. Chỉ nhận điểm cắt khi
    Gain > (log2(N - 1) + Delta) / N,   Delta = log2(3^k - 2) - [k H(S) - k1 H(S1) - k2 H(S2)],
với k, k1, k2 là số lớp có mặt trong S, S1, S2; rồi lặp lại trên hai nửa. Vế phải là chi phí mô tả
điểm cắt, nên điểm cắt chỉ tách được nhiễu sẽ bị từ chối.

Phép này DÙNG NHÃN, nên chỉ được fit trong phần học của fold.
"""

import numpy as np

from categorical_nb import CategoricalNB
from discretization import RoiRac
from preprocessing import BIEN_SO


def entropy(dem):
    """Entropy (bit) theo hàng của bảng số đếm (..., số lớp); hàng rỗng cho 0."""
    dem = np.asarray(dem, dtype=np.float64)
    p = dem / np.maximum(dem.sum(axis=-1, keepdims=True), 1)
    return -(p * np.log2(np.where(p > 0, p, 1))).sum(axis=-1)


def duoc_nhan(dem, trai, phai):
    """Điểm cắt chia dem thành trai và phai có qua tiêu chuẩn MDLP không?"""
    n, (h, h1, h2) = dem.sum(), (entropy(d) for d in (dem, trai, phai))
    k, k1, k2 = ((d > 0).sum() for d in (dem, trai, phai))
    gain = h - (trai.sum() * h1 + phai.sum() * h2) / n
    delta = np.log2(3.0 ** k - 2) - (k * h - k1 * h1 - k2 * h2)
    return gain > (np.log2(n - 1) + delta) / n


def diem_cat(x, y):
    """Các biên trong tăng dần của một biến; rỗng nếu không điểm cắt nào được nhận.

    Bài cùng giá trị luôn ở cùng một phía. Biên là trung điểm hai giá trị kề nhau; nếu làm tròn khiến
    nó bằng giá trị dưới thì lấy giá trị trên, để quy ước khoảng [trái, phải) vẫn tách đúng.
    """
    v, nhom = np.unique(np.asarray(x, dtype=np.float64), return_inverse=True)
    dem = np.stack([np.bincount(nhom, weights=np.asarray(y) == c, minlength=len(v)) for c in (0, 1)], axis=1)
    cong_don = np.vstack([[0, 0], np.cumsum(dem, axis=0)])
    ra, cho = [], [(0, len(v))]
    while cho:
        a, b = cho.pop()  # đoạn gồm các giá trị v[a..b-1]
        if b - a < 2:
            continue
        tong = cong_don[b] - cong_don[a]
        if (tong == 0).any():
            continue
        trai = cong_don[a + 1:b] - cong_don[a]
        phai = tong - trai
        e = (trai.sum(axis=1) * entropy(trai) + phai.sum(axis=1) * entropy(phai)) / tong.sum()
        i = int(np.argmin(e))
        if duoc_nhan(tong, trai[i], phai[i]):
            cat = a + 1 + i  # giá trị đầu tiên của nửa phải
            giua = v[cat - 1] / 2 + v[cat] / 2
            ra.append(giua if giua > v[cat - 1] else v[cat])
            cho += [(a, cat), (cat, b)]
    return np.sort(np.array(ra, dtype=np.float64))


class RoiRacMDLP(RoiRac):
    """Như RoiRac nhưng số khoảng của mỗi biến số do MDLP quyết định. Biến 0/1 giữ nguyên."""

    def __init__(self):
        pass

    def fit(self, X, y):
        self._kiem_tra_huu_han(X)
        self._dat_bien({c: diem_cat(X[c], y) for c in X if c in BIEN_SO}, X)
        return self

    def fit_transform(self, X, y):
        return self.fit(X, y).transform(X)


class QuyTrinhMDLP:
    """E1: MDLP rồi Categorical NB, học từ cùng phần học."""

    def __init__(self, alpha=1.0):
        self.alpha = alpha

    def fit(self, X, y):
        self.roi_rac = RoiRacMDLP()
        M = self.roi_rac.fit_transform(X, y)
        self.mo_hinh = CategoricalNB(self.roi_rac.k_, self.alpha).fit(M, y)
        return self

    def log_xac_suat(self, X):
        return self.mo_hinh.log_xac_suat(self.roi_rac.transform(X))
