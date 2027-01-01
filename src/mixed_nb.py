"""Naive Bayes hỗn hợp Gaussian - Categorical, mã M11 (đề cương 3.5, 4.6)."""

import numpy as np

from categorical_nb import CategoricalNB
from discretization import RoiRac
from evaluation import log_tien_nghiem
from naive_bayes import GaussianNB
from numerical import log_softmax
from preprocessing import BIEN_SO, TienXuLySo

NGUONG_LAP = 0.05


def nhom_gaussian(X, nguong=NGUONG_LAP):
    """Biến số có giá trị phổ biến nhất chiếm DƯỚI nguong số mẫu của X; X là phần học của fold.

    Biến có nhiều giá trị lặp (ví dụ nhiều số 0) không thể gần chuẩn dù biến đổi thế nào. Biến
    0/1 luôn thuộc nhóm phân loại.
    """
    return [c for c in X if c in BIEN_SO and X[c].value_counts(normalize=True).iloc[0] < nguong]


class NaiveBayesHonHop:
    """s_c = log P(c) + tổng (biến Gaussian) log N(x_i) + tổng (biến phân loại) log P(x_j|c).

    Nhóm Gaussian: Yeo-Johnson, chuẩn hóa, Gaussian NB. Nhóm phân loại: equal-frequency 10
    khoảng, Categorical NB với K_i thực tế. Log-prior cộng đúng một lần vì chỉ lấy log_hop_ly
    của hai mô hình con. nhom: ấn định sẵn nhóm Gaussian (dùng trong kiểm tra), mặc định theo quy tắc.
    so_khoang, nguong_lap: để cấu hình khóa ghi tường minh; giá trị mặc định là của đề cương.
    """

    def __init__(self, alpha=1.0, var_smoothing=1e-9, nhom=None, so_khoang=10, nguong_lap=NGUONG_LAP):
        self.alpha, self.var_smoothing, self.nhom = alpha, var_smoothing, nhom
        self.so_khoang, self.nguong_lap = so_khoang, nguong_lap

    def fit(self, X, y):
        self.log_tien_nghiem_ = log_tien_nghiem(y)
        self.cot_gaussian_ = nhom_gaussian(X, self.nguong_lap) if self.nhom is None else list(self.nhom)
        self.cot_phan_loai_ = [c for c in X if c not in self.cot_gaussian_]
        self.phan_ = []  # (các cột, tiền xử lý, mô hình con); nhóm rỗng thì bỏ qua
        if self.cot_gaussian_:
            G = X[self.cot_gaussian_]
            t = TienXuLySo("yeo_johnson").fit(G)
            self.phan_.append((self.cot_gaussian_, t, GaussianNB(self.var_smoothing).fit(t.transform(G), y)))
        if self.cot_phan_loai_:
            C = X[self.cot_phan_loai_]
            r = RoiRac("equal_frequency", self.so_khoang).fit(C)
            self.phan_.append((self.cot_phan_loai_, r, CategoricalNB(r.k_, self.alpha).fit(r.transform(C), y)))
        return self

    def log_xac_suat(self, X):
        return log_softmax(self.log_tien_nghiem_ + np.sum(
            [m.log_hop_ly(t.transform(X[cot])) for cot, t, m in self.phan_], axis=0))
