"""Phân tích thành phần chính bằng SVD, cho thí nghiệm E2 (đề cương 4.5)."""

import numpy as np

from preprocessing import ChuanHoa, TienXuLySo


class PCA:
    """Tiền xử lý, chuẩn hóa MỌI cột, rồi giữ số thành phần ít nhất đạt ty_le phương sai.

    Z = U S V^T là phân rã SVD của dữ liệu đã chuẩn hóa. Các hàng của V^T là hướng chính, phương sai theo
    hướng i là S_i^2 / n. Dùng SVD trên Z thay vì trị riêng của Z^T Z để không bình phương số điều kiện.
    kieu: "chuan_hoa" hoặc "yeo_johnson", áp dụng cho biến số trước khi chuẩn hóa.
    """

    def __init__(self, ty_le, kieu="chuan_hoa"):
        if not 0 < ty_le <= 1:
            raise ValueError("ty_le phải trong (0, 1]")
        self.ty_le, self.kieu = ty_le, kieu

    def fit(self, X):
        self.truoc_ = TienXuLySo(self.kieu).fit(X)
        G = self.truoc_.transform(X)
        self.chuan_hoa_ = ChuanHoa().fit(G)
        _, s, vt = np.linalg.svd(self.chuan_hoa_.transform(G).to_numpy(dtype=np.float64), full_matrices=False)
        self.ty_le_phuong_sai_ = s ** 2 / (s ** 2).sum()
        # 1e-12: tổng tích lũy đúng bằng ty_le về mặt toán học không bị sai số làm tròn đẩy thêm một thành phần
        self.so_thanh_phan_ = int(np.searchsorted(np.cumsum(self.ty_le_phuong_sai_), self.ty_le - 1e-12) + 1)
        self.huong_ = vt[:self.so_thanh_phan_]
        return self

    def transform(self, X):
        return self.chuan_hoa_.transform(self.truoc_.transform(X)).to_numpy(dtype=np.float64) @ self.huong_.T

    def fit_transform(self, X):
        return self.fit(X).transform(X)
