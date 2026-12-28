"""Categorical NB với số nhóm K_i thực tế (đề cương 2.2, 4.4). Phần dùng chung ở naive_bayes.py."""

import numpy as np

from discretization import RoiRac
from naive_bayes import NaiveBayes
from preprocessing import BIEN_SO


class CategoricalNB(NaiveBayes):
    """P(x_i = v | c) = (N_icv + alpha) / (N_c + alpha * K_i), v = 0..K_i-1.

    k: danh sách K_i theo thứ tự cột, do bộ rời rạc hóa cung cấp chứ không đoán từ dữ liệu. Mã
    thuộc miền nhưng chưa gặp trong một lớp có xác suất alpha / (N_c + alpha * K_i); mã ngoài miền
    báo lỗi, vì RoiRac đã đưa mọi giá trị về trong miền.
    """

    def __init__(self, k, alpha=1.0):
        if not (alpha > 0 and np.isfinite(alpha)):
            raise ValueError("alpha phải dương và hữu hạn")
        self.k, self.alpha = np.asarray(k, dtype=int), alpha

    def _ma(self, X):
        """Kiểm tra mã nguyên, trong miền, rồi trả về mảng int."""
        X = np.asarray(X)
        M = X.astype(int)
        if X.shape[1] != len(self.k) or (M != X).any() or (M < 0).any() or (M >= self.k).any():
            raise ValueError("Mã phải là số nguyên trong 0..K_i-1 ở mọi cột")
        return M

    def _fit(self, X, y):
        M = self._ma(X)
        self.dem_ = [np.stack([np.bincount(M[y == c, i], minlength=k) for c in (0, 1)])
                     for i, k in enumerate(self.k)]
        self.n_lop_ = np.bincount(y, minlength=2)[:, None]
        self.lam_tron(self.alpha)

    def lam_tron(self, alpha):
        """Tính lại log_p_ với alpha khác từ bảng đếm đã có, không cần đếm lại dữ liệu."""
        self.alpha = alpha
        self.log_p_ = [np.log(d + alpha) - np.log(self.n_lop_ + alpha * k)
                       for d, k in zip(self.dem_, self.k)]

    def log_hop_ly(self, X):
        """tổng_i log P(x_i | c): tra bảng log_p_ theo mã của từng biến."""
        M, s = self._ma(X), np.zeros((len(X), 2))
        for i, bang in enumerate(self.log_p_):
            s += bang[:, M[:, i]].T
        return s


class QuyTrinhPhanLoai:
    """Rời rạc hóa rồi Categorical NB; biên khoảng, K_i và bảng tần suất học từ cùng phần học.

    khai_du: cộng thêm số nhóm rỗng vào K_i của mỗi biến SỐ, chỉ để đo hậu quả của việc khai sai K_i.
    """

    def __init__(self, kieu, so_khoang, alpha=1.0, khai_du=0):
        self.roi_rac, self.alpha, self.khai_du = RoiRac(kieu, so_khoang), alpha, khai_du

    def fit(self, X, y):
        M = self.roi_rac.fit_transform(X)
        k = [v + self.khai_du * (c in BIEN_SO) for c, v in self.roi_rac.k_.items()]
        self.mo_hinh = CategoricalNB(k, self.alpha).fit(M, y)
        return self

    def log_xac_suat(self, X):
        return self.mo_hinh.log_xac_suat(self.roi_rac.transform(X))
