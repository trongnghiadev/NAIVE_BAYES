"""Hai cải tiến thử sau khi đề tài đã chấm tập kiểm tra: Naive Bayes có trọng số và từ trong tiêu đề.

Naive Bayes cộng bằng chứng của mọi đặc trưng với trọng số 1:
    z(x) = b0 + tổng_i r_i(x),   r_i(x) = log P(x_i | 1) - log P(x_i | 0),   b0 = log P(1) - log P(0).
Temperature Scaling chia tất cả cho cùng một số T, tức mọi trọng số bằng 1/T. Bản có trọng số học riêng từng w_i:
    z_w(x) = b + tổng_i w_i r_i(x),
    J(w, b) = trung bình log(1 + e^z) - y z  +  lam / 2 * tổng_i (w_i - 1/T)^2.
Số hạng phạt kéo w về nghiệm của Temperature Scaling: lam càng lớn càng giống Temperature Scaling. Khi lam > 0,
J lồi chặt theo w; b không bị phạt.

Về mặt mô hình, z_w là hồi quy logistic trên các r_i do Naive Bayes ước lượng, không còn là Naive Bayes thuần.

Tiêu đề: Multinomial NB trên các từ của phần cuối url. Tổng log tỷ số của các từ là MỘT đặc trưng r_i nữa.

Mọi r_i dùng để học w, b, T, lam đều là dự đoán ngoài fold bên trong phần học.
"""

import re

import numpy as np
import pandas as pd

from calibration import Temperature, _kiem_tra, fold_trong, log_p_tu_log_odds, mat_mat
from categorical_nb import QuyTrinhPhanLoai
from data import doc_sach
from evaluation import log_tien_nghiem
from split import doc_file_chia

LUOI_LAM = tuple(10.0 ** k for k in np.arange(-5, 1.01, 0.5))
SO_BAI_TOI_THIEU = 5  # từ có mặt ở ít bài học hơn mức này thì bỏ
ALPHA_TU = 1.0
MAX_LAP, DUNG_SAI = 100, 1e-9


# ---------- Trọng số ----------
def muc_tieu(R, y, w, b, lam, goc):
    return mat_mat(R @ w + b, y) + lam / 2 * ((w - goc) ** 2).sum()


def hoc_trong_so(R, y, lam, goc, b0=0.0):
    """(w, b, số bước) cực tiểu hóa J bằng Newton có giảm một nửa bước; bắt đầu từ w = goc, b = b0.

    Gradient và Hessian tường minh, hệ (d + 1) x (d + 1) giải trực tiếp. goc: số mà mọi w_i được kéo về.
    """
    if not (lam > 0 and np.isfinite(lam)) or not np.isfinite(R).all():
        raise ValueError("Cần lam dương và R hữu hạn")
    n, d = R.shape
    U = np.column_stack([R, np.ones(n)])
    v, phat = np.append(np.full(d, goc), b0), np.append(np.full(d, lam), 0.0)
    f = muc_tieu(R, y, v[:-1], v[-1], lam, goc)
    for lap in range(MAX_LAP):
        p = np.exp(-np.logaddexp(0, -(U @ v)))
        G = U.T @ (p - y) / n + phat * (v - goc)
        if np.abs(G).max() <= DUNG_SAI:
            return v[:-1], v[-1], lap
        buoc, he_so = np.linalg.solve((U.T * (p * (1 - p))) @ U / n + np.diag(phat), G), 1.0
        while True:
            moi = v - he_so * buoc
            fm = muc_tieu(R, y, moi[:-1], moi[-1], lam, goc)
            if fm <= f + 1e-15 or he_so < 1e-10:
                break
            he_so /= 2
        v, f = moi, fm
    raise RuntimeError("Newton không hội tụ")


# ---------- Tiêu đề ----------
def tach_tu(url):
    """Các từ trong phần cuối của url. KHÔNG dùng phần ngày tháng: nó cho biết thời điểm đăng."""
    return re.findall(r"[a-z0-9]+", url.rstrip("/").rsplit("/", 1)[-1].lower())


def doc_tieu_de_train():
    """Danh sách từ của từng bài TRAIN, chỉ số là dong_csv, cùng thứ tự với doc_phan('train')."""
    chia = doc_file_chia("chia_ngau_nhien.csv")
    return doc_sach().loc[chia.loc[chia["tap"] == "train", "dong_csv"], "url"].map(tach_tu)


class TieuDeNB:
    """Multinomial NB: P(từ t | c) = (N_ct + alpha) / (N_c + alpha * V), V là số từ giữ lại ở phần học."""

    def __init__(self, alpha=ALPHA_TU, so_bai_toi_thieu=SO_BAI_TOI_THIEU):
        self.alpha, self.so_bai_toi_thieu = alpha, so_bai_toi_thieu

    def fit(self, tu, y):
        b = pd.DataFrame({"tu": tu.to_numpy(), "y": np.asarray(y)}).rename_axis("bai").reset_index().explode("tu").dropna()
        so_bai = b.drop_duplicates(["bai", "tu"])["tu"].value_counts()
        b = b[b["tu"].isin(so_bai.index[so_bai >= self.so_bai_toi_thieu])]
        dem = b.groupby(["tu", "y"]).size().unstack(fill_value=0).reindex(columns=[0, 1], fill_value=0).sort_index()
        lp = np.log(dem + self.alpha) - np.log(dem.sum() + self.alpha * max(len(dem), 1))
        self.dem_, self.r_ = dem, lp[1] - lp[0]
        return self

    def ty_so(self, tu):
        """Tổng log P(t | 1) - log P(t | 0) trên các từ của từng bài; từ lạ bị bỏ qua."""
        r = self.r_.to_dict()
        return np.array([sum(r.get(t, 0.0) for t in ds) for ds in tu])


# ---------- Mô hình ----------
class NBCaiTien:
    """Categorical NB 10 khoảng kèm hiệu chỉnh, bật tắt được hai cải tiến.

    trong_so=False, tieu_de=None chính là mô hình cuối của đề tài (không kể ngưỡng tau).
    tieu_de: Series các danh sách từ, chỉ số dong_csv; mô hình chỉ tra các bài có trong X được đưa vào.
    """

    def __init__(self, trong_so=False, tieu_de=None, luoi=LUOI_LAM):
        self.trong_so, self.tieu_de, self.luoi = trong_so, tieu_de, luoi

    def _hoc_nen(self, X, y):
        nb = QuyTrinhPhanLoai("equal_frequency", 10).fit(X, y)
        return nb, None if self.tieu_de is None else TieuDeNB().fit(self.tieu_de.loc[X.index], y)

    def _ty_so(self, nen, X):
        nb, td = nen
        M = nb.roi_rac.transform(X).to_numpy()
        R = np.column_stack([lp[1, M[:, i]] - lp[0, M[:, i]] for i, lp in enumerate(nb.mo_hinh.log_p_)])
        return R if td is None else np.column_stack([R, td.ty_so(self.tieu_de.loc[X.index])])

    def fit(self, X, y):
        trong, v = fold_trong(X, y), y.to_numpy()
        R, b0 = None, np.zeros(len(X))  # b0: log tiên nghiệm của mô hình đã dự đoán bài đó
        for hoc, kd in trong:
            r = self._ty_so(self._hoc_nen(X.iloc[hoc], y.iloc[hoc]), X.iloc[kd])
            R = np.empty((len(X), r.shape[1])) if R is None else R
            R[kd], b0[kd] = r, np.subtract(*log_tien_nghiem(v[hoc])[::-1])
        self.T_ = Temperature().fit(*_kiem_tra(R.sum(axis=1) + b0, v)).T_
        self.nen_, self.b0_ = self._hoc_nen(X, y), np.subtract(*log_tien_nghiem(v)[::-1])
        self.cot_ = [*X.columns, *([] if self.tieu_de is None else ["tu_trong_tieu_de"])]
        self.w_, self.b_ = np.full(R.shape[1], 1 / self.T_), self.b0_ / self.T_
        if self.trong_so:
            self._chon_lam(R, b0, v, trong)
            self.w_, self.b_, self.so_buoc_ = hoc_trong_so(R, v, self.lam_, 1 / self.T_, self.b_)
        return self

    def _chon_lam(self, R, b0, y, trong):
        """Log Loss của mỗi lam: học w trên bốn fold trong, chấm trên fold còn lại. Hòa thì lấy lam lớn hơn."""
        J = np.zeros(len(self.luoi))
        for hoc, kd in trong:
            goc = 1 / Temperature().fit(R[hoc].sum(axis=1) + b0[hoc], y[hoc]).T_
            for j, lam in enumerate(self.luoi):
                w, b, _ = hoc_trong_so(R[hoc], y[hoc], lam, goc)
                J[j] += mat_mat(R[kd] @ w + b, y[kd]) * len(kd) / len(y)
        self.J_lam_ = J
        self.lam_ = self.luoi[len(J) - 1 - int(np.argmin(J[::-1]))]

    def log_xac_suat(self, X):
        return log_p_tu_log_odds(self._ty_so(self.nen_, X) @ self.w_ + self.b_)


class DoiChungThemTieuDe:
    """Đối chứng công bằng: mô hình tao_tien_xu_ly + tao_mo_hinh có thêm cột điểm tiêu đề (ngoài fold khi học)."""

    def __init__(self, tao_tien_xu_ly, tao_mo_hinh, tieu_de):
        self.tien_xu_ly, self.mo_hinh, self.tieu_de = tao_tien_xu_ly(), tao_mo_hinh(), tieu_de

    def fit(self, X, y):
        r, tu = np.empty(len(X)), self.tieu_de.loc[X.index]
        for hoc, kd in fold_trong(X, y):
            r[kd] = TieuDeNB().fit(tu.iloc[hoc], y.iloc[hoc]).ty_so(tu.iloc[kd])
        self.td_ = TieuDeNB().fit(tu, y)
        self.mo_hinh.fit(np.column_stack([self.tien_xu_ly.fit_transform(X), r]), y)
        return self

    def log_xac_suat(self, X):
        return self.mo_hinh.log_xac_suat(np.column_stack([self.tien_xu_ly.transform(X), self.td_.ty_so(self.tieu_de.loc[X.index])]))
