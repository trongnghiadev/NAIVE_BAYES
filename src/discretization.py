"""Rời rạc hóa cho nhánh Categorical: equal-width và equal-frequency (đề cương 3.5).

Quy ước biên: khoảng thứ j là [e_j, e_{j+1}), chứa biên TRÁI; khoảng cuối chứa cả biên phải. Chỉ
các biên trong được dùng khi gán, nên giá trị ngoài miền đã học tự rơi vào khoảng đầu hoặc cuối.
Cùng quy ước với KBinsDiscretizer và np.digitize(right=False).

K_i là số khoảng còn lại sau khi gộp biên trùng, không phải số khoảng danh nghĩa.

Chạy: docker compose run --rm lab python src/discretization.py
Sinh: results/dac_trung/ (chỉ dùng train)
"""

import numpy as np
import pandas as pd

from data import GOC_REPO, ghi_csv
from feature_sets import NGUONG_TRUNG, SO_NHOM, tao_bo
from preprocessing import BIEN_SO, la_hang
from split import doc_fold, doc_phan

THU_MUC_KET_QUA = GOC_REPO / "results" / "dac_trung"
KIEU = ("equal_width", "equal_frequency")
SO_KHOANG = (3, 5, 7, 10)
RONG_TOI_THIEU = 1e-8  # hai biên cách nhau không quá mức này coi là trùng, như scikit-learn


def bien_trong(x, kieu, so_khoang):
    """Các biên trong (không gồm min, max) của một biến; mảng rỗng nghĩa là chỉ có 1 khoảng.

    Equal-frequency lấy phân vị kiểu averaged_inverted_cdf: khi n*p là số nguyên thì lấy trung
    bình hai giá trị kề nhau, khác nội suy tuyến tính mặc định của NumPy.
    """
    if la_hang(x):
        return np.empty(0)
    if kieu == "equal_width":
        return np.linspace(x.min(), x.max(), so_khoang + 1)[1:-1]
    e = np.percentile(x, np.linspace(0, 100, so_khoang + 1), method="averaged_inverted_cdf")
    e = e[np.diff(e, prepend=-np.inf) > RONG_TOI_THIEU]
    return e[1:-1]


class RoiRac:
    """Chuyển bảng đặc trưng thành mã nguyên 0..K_i-1.

    Biến số: biên học từ phần học. Biến 0/1: giữ nguyên, K = 2. Biến danh nghĩa (chu_de,
    ngay_dang): giữ nguyên, K theo định nghĩa. K của hai loại sau không phụ thuộc dữ liệu, nên một
    cờ hiếm vắng mặt ở phần học vẫn có đủ hai mã. K_i nằm trong k_, theo thứ tự cột.
    """

    def __init__(self, kieu, so_khoang):
        if kieu not in KIEU or so_khoang < 2:
            raise ValueError(f"Cấu hình rời rạc hóa không hợp lệ: {kieu}, {so_khoang}")
        self.kieu, self.so_khoang = kieu, so_khoang

    def fit(self, X):
        self._kiem_tra_huu_han(X)
        self._dat_bien({c: bien_trong(X[c].to_numpy(dtype=np.float64), self.kieu, self.so_khoang)
                        for c in X if c in BIEN_SO}, X)
        return self

    def _dat_bien(self, bien, X):
        """Ghi biên trong của các biến số và K_i thực tế của mọi cột."""
        self.bien_ = bien
        self.k_ = pd.Series({c: len(bien[c]) + 1 if c in bien else SO_NHOM.get(c, 2) for c in X})

    def transform(self, X):
        self._kiem_tra_huu_han(X)
        ra = {}
        for c, k in self.k_.items():
            if c in self.bien_:
                ra[c] = np.searchsorted(self.bien_[c], X[c].to_numpy(dtype=np.float64), side="right")
            else:
                if not X[c].isin(range(k)).all():
                    raise ValueError(f"{c} có mã ngoài 0..{k - 1}")
                ra[c] = X[c].to_numpy().astype(int)
        return pd.DataFrame(ra, index=X.index)

    def fit_transform(self, X):
        return self.fit(X).transform(X)

    @staticmethod
    def _kiem_tra_huu_han(X):
        if not np.isfinite(X.to_numpy(dtype=np.float64)).all():
            raise ValueError("Có giá trị thiếu hoặc vô hạn")


# ---------- Bảng cho báo cáo ----------
def bang_cau_hinh(X, cac_fold):
    """Mỗi cấu hình x fold: số biến thiếu khoảng, số biến còn 1 khoảng, tổng K, số khoảng rỗng.

    Fold đánh số từ 1 cho khớp báo cáo. Chỉ tính 44 biến số. Khoảng rỗng: không có bài nào của
    phần học, thường gặp ở equal-width khi biến lệch mạnh; vẫn được tính trong K_i.
    """
    dong = []
    for kieu in KIEU:
        for b in SO_KHOANG:
            for i, (hoc, _) in enumerate(cac_fold, 1):
                H = X.iloc[hoc][BIEN_SO]
                bo = RoiRac(kieu, b).fit(H)
                ma = bo.transform(H)
                co_bai = sum(ma[c].nunique() for c in ma)
                lon_nhat = pd.Series({c: ma[c].value_counts(normalize=True).max() for c in ma})
                dong.append({"kieu": kieu, "so_khoang": b, "fold": i,
                             "so_bien_duoi_danh_nghia": int((bo.k_ < b).sum()),
                             "so_bien_mot_khoang": int((bo.k_ == 1).sum()),
                             "tong_k": int(bo.k_.sum()),
                             "so_khoang_rong": int(bo.k_.sum() - co_bai),
                             "so_bien_mot_khoang_chua_tren_95pt": int((lon_nhat > 0.95).sum())})
    return pd.DataFrame(dong)


def bang_k_equal_frequency(X, cac_fold, so_khoang=10):
    """K_i của 44 biến số theo từng fold, và tỷ lệ giá trị phổ biến nhất trên train."""
    b = pd.DataFrame({f"k_fold_{i}": RoiRac("equal_frequency", so_khoang).fit(X.iloc[hoc][BIEN_SO]).k_
                      for i, (hoc, _) in enumerate(cac_fold, 1)})
    b["so_gia_tri_khac_nhau"] = X[BIEN_SO].nunique()
    b["ty_le_gia_tri_pho_bien_nhat"] = [
        round(X[c].value_counts(normalize=True).iloc[0], 4) for c in BIEN_SO]
    return b.rename_axis("bien").reset_index()


def bang_bo_dac_trung(X, cac_fold):
    """Số chiều của ba bộ, chia theo loại biến, và tổng K_i (equal-frequency 10, fold 1)."""
    dong = []
    for ten in ("FS0", "FS1", "FS2"):
        B = tao_bo(X, ten)
        k = RoiRac("equal_frequency", 10).fit(B.iloc[cac_fold[0][0]]).k_
        r = B[[c for c in B if c not in SO_NHOM]].corr().abs().to_numpy()
        so, danh = sum(c in BIEN_SO for c in B), sum(c in SO_NHOM for c in B)
        dong.append({"bo": ten, "so_chieu": B.shape[1], "bien_so": so,
                     "bien_nhi_phan": B.shape[1] - so - danh, "bien_danh_nghia": danh,
                     "tong_k_fold_1": int(k.sum()),
                     "so_cap_r_tren_0_9": int((np.triu(r, 1) > NGUONG_TRUNG).sum())})
    return pd.DataFrame(dong)


def bang_co(X):
    """Số bài train có cờ bằng 1, theo từng cờ của FS1."""
    co = tao_bo(X, "FS1").iloc[:, X.shape[1]:]
    return co.sum().rename_axis("co").reset_index(name="so_bai_bang_1")


def bang_ket_qua(X, cac_fold):
    """{tên file: bảng}, mọi số liệu của report/06."""
    return {"cau_hinh_roi_rac.csv": bang_cau_hinh(X, cac_fold),
            "k_equal_frequency_10.csv": bang_k_equal_frequency(X, cac_fold),
            "bo_dac_trung.csv": bang_bo_dac_trung(X, cac_fold),
            "co_fs1.csv": bang_co(X)}


def main():
    THU_MUC_KET_QUA.mkdir(parents=True, exist_ok=True)
    X, _ = doc_phan("train")
    for ten, bang in bang_ket_qua(X, doc_fold()).items():
        ghi_csv(bang, THU_MUC_KET_QUA / ten)
        print(f"--- {ten}\n{bang.to_string(index=False)}")


if __name__ == "__main__":
    main()
