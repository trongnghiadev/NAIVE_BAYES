"""Naive Bayes địa phương và biến hàng xóm (report/31). Khám phá, chỉ dùng TRAIN."""

import numpy as np

from calibration import fold_trong
from data_nb import _hoi_quy
from research_nb import MaHoa
from preprocessing import BIEN_SO

LDA = [f"LDA_0{i}" for i in range(5)]


def hang(cot, moc):
    """Thứ hạng phần trăm (0-1) của từng giá trị so với mảng moc đã sắp xếp; giá trị bằng nhau lấy hạng giữa."""
    return (np.searchsorted(moc, cot, "left") + np.searchsorted(moc, cot, "right")) / (2 * len(moc))


class KhongGian:
    """Đưa các biến về thứ hạng 0-1 theo phần học rồi tìm k bài gần nhất (khoảng cách Euclid bình phương)."""

    def fit(self, X):
        self.moc_ = [np.sort(X.iloc[:, i].to_numpy(dtype=np.float64)) for i in range(X.shape[1])]
        self.A_ = self.chuyen(X)
        return self

    def chuyen(self, X):
        return np.column_stack([hang(X.iloc[:, i].to_numpy(dtype=np.float64), m) for i, m in enumerate(self.moc_)]).astype(np.float32)

    def gan(self, X, k, bo_chinh_no=False, lo=1000):
        """(vị trí, khoảng cách bình phương) của k bài học gần nhất, không theo thứ tự. bo_chinh_no: X là chính phần học."""
        Q, n2 = self.chuyen(X), (self.A_ ** 2).sum(axis=1)
        vt, kc = np.empty((len(Q), k), dtype=np.int64), np.empty((len(Q), k), dtype=np.float32)
        for a in range(0, len(Q), lo):
            q = Q[a:a + lo]
            D = (q ** 2).sum(axis=1)[:, None] + n2 - 2 * q @ self.A_.T
            if bo_chinh_no:
                D[np.arange(len(q)), np.arange(a, a + len(q))] = np.inf
            i = np.argpartition(D, k - 1, axis=1)[:, :k]
            vt[a:a + lo], kc[a:a + lo] = i, np.take_along_axis(D, i, axis=1)
        return vt, np.maximum(kc, 0)


class HangXom:
    """Mỗi cột: log tỷ số của một biến mới = tỷ lệ Popular (hoặc trung bình ln shares) của k bài HỌC giống nhất.

    Ba cách đo giống nhau: chủ đề (LDA và kênh), từ khóa (kw_*), nội dung và bài được dẫn (các biến còn lại). Bài thuộc
    phần học không được tính là hàng xóm của chính nó.
    """

    tuong_tac = False

    def __init__(self, shares, cac_k=(50, 200), so_khoang=20):
        self.shares, self.cac_k, self.b = shares, cac_k, so_khoang

    def _nhom(self, X):
        cd = [c for c in X if c in LDA or c.startswith("data_channel_is_")]
        kw = [c for c in X if c.startswith("kw_")]
        return [cd, kw, [c for c in X if c not in cd and c not in kw and not c.startswith("weekday_is_")]]

    def _bien(self, X, trong):
        ra = []
        for c, g in zip(self.nhom_, self.kg_):
            vt, kc = g.gan(X[c], max(self.cac_k), trong)
            vt = np.take_along_axis(vt, np.argsort(kc, axis=1, kind="stable"), axis=1)
            ra += [q[vt[:, :k]].mean(axis=1) for k in self.cac_k for q in (self.y_, self.ls_)]
        return np.column_stack(ra)

    def fit(self, X, y, s):
        self.nhom_ = [n for n in self._nhom(X) if n]
        self.y_, self.ls_ = np.asarray(y, dtype=np.float64), np.log(self.shares.loc[X.index].to_numpy(dtype=np.float64))
        self.kg_ = [KhongGian().fit(X[c]) for c in self.nhom_]
        V, n = self._bien(X, True), np.bincount(y, weights=s)
        self.cat_ = [np.unique(np.quantile(v, np.linspace(0, 1, self.b + 1)[1:-1])) for v in V.T]
        self.r_ = []
        for v, c in zip(V.T, self.cat_):
            dem = np.bincount(np.searchsorted(c, v, "right") * 2 + y, weights=s, minlength=2 * (len(c) + 1)).reshape(-1, 2)
            lp = np.log(dem + 1) - np.log(n + len(c) + 1)
            self.r_.append(lp[:, 1] - lp[:, 0])
        return self

    def transform(self, X):
        return np.column_stack([r[np.searchsorted(c, v, "right")] for v, c, r in zip(self._bien(X, False).T, self.cat_, self.r_)])


class GiaTri:
    """Coi mỗi GIÁ TRỊ của biến số là một loại. Cột = log P(x = v | 1) / P(x = v | 0) = logit P(1 | x = v) - logit P(1).

    P(1 | x = v) được kéo về tỷ lệ của khoảng chứa v bằng kappa bài giả; giá trị chưa gặp nhận đúng tỷ lệ của khoảng.
    """

    tuong_tac = False

    def __init__(self, kappa=10.0, so_khoang=20):
        self.kappa, self.b = kappa, so_khoang

    def fit(self, X, y, s):
        self.cot_ = [c for c in X if c in BIEN_SO]
        self.pi_, self.bang_ = float(s @ y / s.sum()), []
        for c in self.cot_:
            x = X[c].to_numpy(dtype=np.float64)
            cat = np.unique(np.quantile(x, np.linspace(0, 1, self.b + 1)[1:-1]))
            k = np.searchsorted(cat, x, "right")
            n, n1 = np.bincount(k, s, len(cat) + 1), np.bincount(k, s * y, len(cat) + 1)
            p = (n1 + 1) / (n + 2)
            v, i = np.unique(x, return_inverse=True)
            self.bang_.append((cat, p, v, np.bincount(i, s), np.bincount(i, s * y)))
        return self

    def _tra(self, x, v):
        i = np.minimum(np.searchsorted(v, x), len(v) - 1)
        return i, v[i] == x

    def so_lan(self, X):
        ra = []
        for c, (_, _, v, n, _) in zip(self.cot_, self.bang_):
            i, co = self._tra(X[c].to_numpy(dtype=np.float64), v)
            ra.append(np.where(co, n[i], 0))
        return np.column_stack(ra)

    def transform(self, X):
        ra = []
        for c, (cat, p, v, n, n1) in zip(self.cot_, self.bang_):
            x = X[c].to_numpy(dtype=np.float64)
            i, co = self._tra(x, v)
            q = p[np.searchsorted(cat, x, "right")]
            r = np.where(co, (n1[i] + self.kappa * q) / (n[i] + self.kappa), q)
            ra.append(np.log(r / (1 - r)) - np.log(self.pi_ / (1 - self.pi_)))
        return np.column_stack(ra)


class TongHop:
    """Tổ hợp vài mô hình Naive Bayes: tổng w_k * log-odds_k + b, học từ điểm ngoài fold của từng mô hình."""

    def __init__(self, *tao):
        self.tao = tao

    def fit(self, X, y, ngay):
        self.m_ = [t().fit(X, y, ngay) for t in self.tao]
        self.w_, self.b_ = _hoi_quy(np.column_stack([m.z_ngoai_ for m in self.m_]), y)
        return self

    def log_odds(self, X):
        return np.column_stack([m.log_odds(X) for m in self.m_]) @ self.w_ + self.b_


class DemDiaPhuong:
    """Naive Bayes học riêng cho từng bài cần chấm, từ k bài học giống nó nhất (Locally Weighted Naive Bayes).

    Bài học ở xa có trọng số nhỏ hơn: 1 - d^2 / d_max^2. Xác suất từng ô được kéo về bảng của mọi bài bằng KAPPA bài giả.
    """

    def __init__(self, k, so_khoang=5, kappa=30.0):
        self.k, self.b, self.kappa = k, so_khoang, kappa

    def fit(self, X, y):
        self.ma_, self.kg_ = MaHoa(self.b).fit(X), KhongGian().fit(X)
        self.M_, self.y_ = self.ma_.transform(X).astype(np.int16), np.asarray(y)
        n = np.bincount(self.y_)
        self.pi_ = n / n.sum()
        self.P_ = [np.array([(np.bincount(self.M_[self.y_ == c, j], minlength=k) + 1) / (n[c] + k) for c in (0, 1)]) for j, k in enumerate(self.ma_.k)]
        return self

    def log_odds(self, X, lo=200):
        vt, kc = self.kg_.gan(X, min(self.k, len(self.y_)))
        w = 1 - kc / (kc.max(axis=1, keepdims=True) + 1e-9)
        M, z = self.ma_.transform(X).astype(np.int16), np.empty(len(X))
        for a in range(0, len(X), lo):
            i, q, m = vt[a:a + lo], w[a:a + lo], M[a:a + lo]
            bang, lop = self.M_[i] == m[:, None, :], self.y_[i]
            lp = []
            for c in (0, 1):
                v = (q * (lop == c)).astype(np.float32)
                nc, dem = v.sum(axis=1), np.einsum("ik,ikj->ij", v, bang)
                P = np.column_stack([p[c][m[:, j]] for j, p in enumerate(self.P_)])
                lp.append(np.log(nc + self.kappa * self.pi_[c]) + np.log((dem + self.kappa * P) / (nc[:, None] + self.kappa)).sum(axis=1))
            z[a:a + lo] = lp[1] - lp[0]
        return z


class NBDiaPhuong:
    """Chọn biến như mô hình nền, rồi Naive Bayes địa phương trên các biến đó; w * z + b học ngoài fold.

    kem_nen: thêm log-odds của mô hình nền, tức hai hệ số.
    """

    def __init__(self, tao_nen, k, kem_nen=False):
        self.tao_nen, self.k, self.kem_nen = tao_nen, k, kem_nen

    def fit(self, X, y, ngay):
        self.nen_ = self.tao_nen().fit(X, y, ngay)
        self.cot_, z = list(X.columns[self.nen_.chon_]), np.empty(len(y))
        Z, v = X[self.cot_], y.to_numpy()
        for hoc, kd in fold_trong(X, y):
            z[kd] = DemDiaPhuong(self.k).fit(Z.iloc[hoc], v[hoc]).log_odds(Z.iloc[kd])
        self.dp_ = DemDiaPhuong(self.k).fit(Z, v)
        F = np.column_stack([z, self.nen_.z_ngoai_] if self.kem_nen else [z])
        self.w_, self.b_ = _hoi_quy(F, y)
        self.z_ngoai_ = F @ self.w_ + self.b_
        return self

    def log_odds(self, X):
        z = self.w_[0] * self.dp_.log_odds(X[self.cot_]) + self.b_
        return z + self.w_[1] * self.nen_.log_odds(X) if self.kem_nen else z
