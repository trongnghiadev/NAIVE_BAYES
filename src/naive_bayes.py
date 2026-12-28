"""Naive Bayes trong miền log: phần dùng chung và Gaussian NB (đề cương 2.2, 4.4).

Điểm log của lớp c: s_c = log P(c) + tổng_i log P(x_i | c). Mỗi mô hình con chỉ cài đặt
log_hop_ly (phần tổng), còn log-prior được cộng đúng một lần ở NaiveBayes.diem.
Categorical NB nằm ở categorical_nb.py, Naive Bayes hỗn hợp ở mixed_nb.py.
"""

import numpy as np

from evaluation import log_tien_nghiem


def log_softmax(s):
    """log P(c|x) = s_c - log tổng_c exp(s_c), mỗi hàng một mẫu.

    Trừ max trước khi lấy exp nên số hạng lớn nhất luôn là 1: không tràn số, và mẫu số không bao
    giờ bằng 0. Cài đặt gọn của Log-Sum-Exp; src/numerical.py (ngày 11) thay phần này ở một chỗ.
    """
    s = np.asarray(s, dtype=np.float64)
    m = s.max(axis=1, keepdims=True)
    if not np.isfinite(m).all():
        raise ValueError("Có mẫu mà mọi điểm log bằng -inf, hoặc điểm là NaN/+inf")
    d = s - m
    return d - np.log(np.exp(d).sum(axis=1, keepdims=True))


class NaiveBayes:
    """Phần chung: log-prior, điểm log và log hậu nghiệm của hai lớp 0, 1."""

    def fit(self, X, y):
        self.log_tien_nghiem_ = log_tien_nghiem(y)
        self.cot_ = list(getattr(X, "columns", range(np.shape(X)[1])))
        self._fit(X, np.asarray(y))
        return self

    def diem(self, X):
        """s_c = log P(c) + log P(x|c), mảng n x 2."""
        if list(getattr(X, "columns", range(np.shape(X)[1]))) != self.cot_:
            raise ValueError("Các cột khác lúc fit")
        return self.log_tien_nghiem_ + self.log_hop_ly(X)

    def log_xac_suat(self, X):
        return log_softmax(self.diem(X))


class GaussianNB(NaiveBayes):
    """P(x_i|c) là mật độ chuẩn N(trung_binh_[c, i], phuong_sai_[c, i]).

    Phương sai chia cho N_c (ước lượng hợp lý cực đại), rồi cộng epsilon = var_smoothing * phương
    sai lớn nhất của các biến trên phần học, như scikit-learn. Mọi biến được cộng cùng một lượng,
    nên khi các biến khác thang đo, biến có phương sai nhỏ bị làm phẳng.
    """

    def __init__(self, var_smoothing=1e-9):
        if not var_smoothing >= 0:
            raise ValueError("var_smoothing phải không âm")
        self.var_smoothing = var_smoothing

    def _fit(self, X, y):
        X = np.asarray(X, dtype=np.float64)
        if not np.isfinite(X).all():
            raise ValueError("Có giá trị thiếu hoặc vô hạn")
        self.epsilon_ = self.var_smoothing * X.var(axis=0).max()
        self.trung_binh_ = np.stack([X[y == c].mean(axis=0) for c in (0, 1)])
        self.phuong_sai_ = np.stack([X[y == c].var(axis=0) for c in (0, 1)]) + self.epsilon_
        if (self.phuong_sai_ <= 0).any():
            raise ValueError("Có phương sai bằng 0 sau làm trơn: biến hằng trong một lớp")

    def log_hop_ly(self, X):
        """tổng_i log N(x_i; mu, v) = -1/2 tổng_i [ log(2 pi v) + (x_i - mu)^2 / v ]."""
        X = np.asarray(X, dtype=np.float64)
        return np.column_stack([
            -0.5 * (np.log(2 * np.pi * v).sum() + ((X - mu) ** 2 / v).sum(axis=1))
            for mu, v in zip(self.trung_binh_, self.phuong_sai_)])
