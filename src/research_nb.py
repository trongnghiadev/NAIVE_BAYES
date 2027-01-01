"""Các mô hình họ Naive Bayes dùng trong vòng nghiên cứu cải tiến (report/27). Khám phá, chỉ dùng TRAIN.

Mọi mô hình có dạng  z(x) = b + tổng_j w_j f_j(x),  trong đó f_j là log tỷ số hợp lý do một KHỐI ước lượng bằng
tần suất có làm trơn:
* DonBien:  f_i = log P(x_i|1) / P(x_i|0)                                  (Naive Bayes thường)
* CapBien:  f_ij = log P(x_i,x_j|1) / P(x_i,x_j|0) - f_i - f_j, chỉ m cặp có tương tác mạnh nhất
* Tan:      f_i = log P(x_i|x_cha,1) / P(x_i|x_cha,0), cây Chow-Liu theo thông tin tương hỗ có điều kiện
* Aode:     một cột, log tỷ số của trung bình các mô hình một cha (mỗi biến lần lượt làm cha)

Đầu ra: "nhiet_do" (mọi w = 1/T) hoặc "trong_so" (học w bằng Newton, phạt lam * (w - đích)^2, đích 1/T cho khối đầu,
0 cho cột tương tác). Mọi f dùng để học w, T, lam đều là giá trị NGOÀI FOLD bên trong phần học.

tau: trọng số bài học giảm theo tuổi, exp(-tuổi / tau ngày). MoHinhTheoO học một hệ số cho TỪNG Ô của từng biến.
"""

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.linalg.blas import dsyrk

from calibration import MIEN_LOG_T, fold_trong, log_p_tu_log_odds
from discretization import RoiRac, bien_trong
from feature_selection import mi_tu_bang_dem
from optimization import brent_co_chan
from preprocessing import BIEN_SO

KAPPA = 10.0  # làm trơn P(x_j | cha, lớp) về P(x_j | lớp), tính bằng số bài giả
SO_BAI_CHA = 30  # AODE: giá trị cha gặp ít hơn mức này thì không làm cha
LUOI = tuple(10.0 ** k for k in np.arange(1, -5.01, -0.5))


def mat_mat_ts(z, y, s):
    return float(s @ (np.logaddexp(0, z) - y * z)) / s.sum()


def nhiet_do(z, y, s):
    return 10.0 ** brent_co_chan(lambda t: mat_mat_ts(z / 10.0 ** t, y, s), *MIEN_LOG_T, 1e-3).x


def newton(F, y, s, phat, dich, v0, max_lap=60, dung_sai=1e-7):
    """(w, b) cực tiểu hóa mất mát log có trọng số bài s, cộng 1/2 tổng phat_j (w_j - dich_j)^2; b không bị phạt."""
    U, s = np.column_stack([F, np.ones(len(F))]), s / s.sum()
    phat, dich, v = np.append(phat, 0.0), np.append(dich, 0.0), np.array(v0, dtype=np.float64)
    J = lambda v, z: float(s @ (np.logaddexp(0, z) - y * z)) + 0.5 * float(phat @ (v - dich) ** 2)  # noqa: E731
    z = U @ v
    f = J(v, z)
    for _ in range(max_lap):
        p = np.exp(-np.logaddexp(0, -z))
        G = U.T @ (s * (p - y)) + phat * (v - dich)
        if np.abs(G).max() < dung_sai:
            return v
        H = dsyrk(1.0, (U * np.sqrt(s * p * (1 - p))[:, None]).T)  # chỉ nửa trên, H đối xứng xác định dương
        H[np.diag_indices_from(H)] += phat + 1e-10
        d, h = cho_solve(cho_factor(H), G), 1.0
        while True:
            moi = v - h * d
            zm = U @ moi
            fm = J(moi, zm)
            if fm <= f + 1e-14 or h < 1e-8:
                break
            h /= 2
        v, z, f = moi, zm, fm
    raise RuntimeError("Newton không hội tụ")


# ---------- Mã hóa ----------
class MaHoa:
    """Rời rạc hóa equal-frequency; transform trả về mảng mã, dau là vị trí cột đầu của từng biến khi trải one-hot."""

    def __init__(self, so_khoang):
        self.r = RoiRac("equal_frequency", so_khoang)

    def fit(self, X):
        self.r._kiem_tra_huu_han(X)
        so = [c for c in X if c in BIEN_SO or c.endswith("_hang")]
        self.r._dat_bien({c: bien_trong(X[c].to_numpy(dtype=np.float64), self.r.kieu, self.r.so_khoang) for c in so}, X)
        self.k = self.r.k_.to_numpy()
        self.dau = np.concatenate([[0], np.cumsum(self.k)])
        return self

    def transform(self, X):
        return self.r.transform(X).to_numpy()

    def one_hot(self, M, s=None):
        B = np.zeros((len(M), self.dau[-1]))
        B[np.arange(len(M))[:, None], M + self.dau[:-1]] = 1.0 if s is None else s[:, None]
        return B

    def dem_cheo(self, M, y, s):
        """[C0, C1]: C_c[u, v] là tổng trọng số bài lớp c có cả ô u và ô v; đường chéo là đếm từng ô."""
        return [self.one_hot(M[y == c]).T @ self.one_hot(M[y == c], s[y == c]) for c in (0, 1)]


# ---------- Khối ----------
class DonBien:
    """Log tỷ số của từng biến, Laplace alpha = 1."""

    tuong_tac = False

    def __init__(self, so_khoang=10, lan=0.0):
        self.so_khoang, self.lan = so_khoang, lan  # lan: độ rộng nhân Gauss (số khoảng) san số đếm giữa các khoảng kề nhau

    def fit(self, X, y, s):
        self.ma = MaHoa(self.so_khoang).fit(X)
        M, n = self.ma.transform(X), np.bincount(y, weights=s)
        cot_so = [c in self.ma.r.bien_ for c in X]
        self.r_ = []
        for i, k in enumerate(self.ma.k):
            d = np.bincount(M[:, i] * 2 + y, weights=s, minlength=2 * k).reshape(k, 2)
            if self.lan and cot_so[i]:
                W = np.exp(-0.5 * (np.subtract.outer(np.arange(k), np.arange(k)) / self.lan) ** 2)
                d = (W / W.sum(axis=0)) @ d  # mỗi cột của W có tổng 1 nên tổng số đếm không đổi
            lp = np.log(d + 1) - np.log(n + k)
            self.r_.append(lp[:, 1] - lp[:, 0])
        return self

    def transform(self, X):
        M = self.ma.transform(X)
        return np.column_stack([r[M[:, i]] for i, r in enumerate(self.r_)])


class CapBien:
    """m cặp biến có lượng tương tác I(X_i,X_j;Y) - I(X_i;Y) - I(X_j;Y) lớn nhất, đã trừ phần dương do ngẫu nhiên.

    Phần trừ (K_i - 1)(K_j - 1) / (2n) là kỳ vọng xấp xỉ của lượng này khi không có tương tác. Bảng hai chiều được
    làm trơn về tích hai bảng một chiều của từng lớp (KAPPA bài giả), nên ô hiếm cho f_ij gần 0.
    """

    tuong_tac = True

    def __init__(self, m=30, so_khoang=4, trung_lap=False):
        self.m, self.so_khoang, self.trung_lap = m, so_khoang, trung_lap  # trung_lap: lấy cặp trùng thông tin nhất
        self.co_dinh = None  # danh sách cặp ấn định sẵn, để cột thứ q là CÙNG một cặp ở mọi fold trong

    def fit(self, X, y, s):
        self.ma = a = MaHoa(self.so_khoang).fit(X)
        C, d, n = a.dem_cheo(a.transform(X), y, s), len(a.k), s.sum()
        o = [slice(a.dau[i], a.dau[i + 1]) for i in range(d)]
        bien = [[np.diag(c)[o[i]] for c in C] for i in range(d)]
        mi = [mi_tu_bang_dem(np.stack(b)) for b in bien]
        diem = np.full((d, d), -np.inf)
        for i in range(d):
            for j in range(i + 1, d):
                if a.k[i] > 1 and a.k[j] > 1:
                    diem[i, j] = (mi_tu_bang_dem(np.stack([c[o[i], o[j]].ravel() for c in C])) - mi[i] - mi[j]
                                  - (a.k[i] - 1) * (a.k[j] - 1) / (2 * n))
        if self.trung_lap:
            diem = np.where(np.isfinite(diem), -diem, -np.inf)
        chon = np.argsort(-diem, axis=None, kind="stable")[:self.m]
        self.cap_ = [divmod(int(c), d) for c in chon if np.isfinite(diem.flat[c])]
        if self.co_dinh is not None:
            self.cap_ = list(self.co_dinh)
        self.diem_ = [float(diem[c]) for c in self.cap_]
        self.f_ = []
        for i, j in self.cap_:
            lp = []
            for c in (0, 1):
                nc, pi, pj = bien[i][c].sum(), bien[i][c] + 1, bien[j][c] + 1
                e = np.outer(pi / pi.sum(), pj / pj.sum())
                lp.append(np.log((C[c][o[i], o[j]] + KAPPA * e) / (nc + KAPPA)) - np.log(e))
            self.f_.append(lp[1] - lp[0])
        return self

    def transform(self, X):
        M = self.ma.transform(X)
        return np.column_stack([f[M[:, i], M[:, j]] for (i, j), f in zip(self.cap_, self.f_)])


def _dieu_kien(C, a, n_lop, kappa=KAPPA):
    """L[c][u, v] = log P(ô v | ô u, lớp c), làm trơn về P(ô v | lớp c)."""
    ra = []
    for c in (0, 1):
        dem = np.diag(C[c])
        bien = np.concatenate([(dem[a.dau[i]:a.dau[i + 1]] + 1) / (n_lop[c] + k) for i, k in enumerate(a.k)])
        ra.append(np.log((C[c] + kappa * bien) / (dem[:, None] + kappa)))
    return ra


class Tan:
    """Tree-Augmented Naive Bayes: mỗi biến có thêm tối đa một cha, cây khung lớn nhất theo I(X_i; X_j | Y)."""

    tuong_tac = False

    def __init__(self, so_khoang=5):
        self.so_khoang = so_khoang

    def fit(self, X, y, s):
        self.ma = a = MaHoa(self.so_khoang).fit(X)
        C, d, n = a.dem_cheo(a.transform(X), y, s), len(a.k), np.bincount(y, weights=s)
        I = np.zeros((d, d))
        for i in range(d):
            for j in range(i + 1, d):
                I[i, j] = I[j, i] = sum(n[c] / n.sum() * mi_tu_bang_dem(C[c][a.dau[i]:a.dau[i + 1], a.dau[j]:a.dau[j + 1]]) for c in (0, 1))
        self.cha_, trong, tot = np.full(d, -1), np.zeros(d, dtype=bool), I[0].copy()
        nguon = np.zeros(d, dtype=int)
        trong[0] = True
        for _ in range(d - 1):  # Prim
            j = int(np.argmax(np.where(trong, -np.inf, tot)))
            self.cha_[j], trong[j] = nguon[j], True
            hon = I[j] > tot
            tot, nguon = np.where(hon, I[j], tot), np.where(hon, j, nguon)
        L = _dieu_kien(C, a, n)
        self.L_ = L[1] - L[0]
        g = np.log(np.diag(C[1])[:a.k[0]] + 1) - np.log(np.diag(C[0])[:a.k[0]] + 1)
        self.goc_ = g - np.log(n[1] + a.k[0]) + np.log(n[0] + a.k[0])
        return self

    def transform(self, X):
        M = self.ma.transform(X)
        V = M + self.ma.dau[:-1]
        return np.column_stack([self.goc_[M[:, 0]] if p < 0 else self.L_[V[:, p], V[:, j]] for j, p in enumerate(self.cha_)])


class Aode:
    """Averaged One-Dependence Estimators: P(c, x) = trung bình theo i của P(c, x_i) tích_j P(x_j | x_i, c)."""

    tuong_tac = False

    def __init__(self, so_khoang=5, kappa=KAPPA):
        self.so_khoang, self.kappa = so_khoang, kappa

    def fit(self, X, y, s):
        self.ma = a = MaHoa(self.so_khoang).fit(X)
        C, n = a.dem_cheo(a.transform(X), y, s), np.bincount(y, weights=s)
        self.L_ = _dieu_kien(C, a, n, self.kappa)
        dem = [np.diag(c) for c in C]
        K = np.repeat(a.k, a.k)
        self.cha_ = [np.log((dem[c] + 1) / (n[c] + K)) for c in (0, 1)]  # log P(x_i | c); tiên nghiệm để cho b
        self.du_ = dem[0] + dem[1] >= SO_BAI_CHA
        return self

    def _diem(self, X):
        """[S0, S1, V]: S_c[n, i] = log P(x_i | c) + tổng_j log P(x_j | x_i, c), mỗi cột là một mô hình lấy x_i làm cha."""
        M, ra = self.ma.transform(X), []
        V, B, hang = M + self.ma.dau[:-1], self.ma.one_hot(M), np.arange(len(M))[:, None]
        for c in (0, 1):
            tong = B @ self.L_[c].T  # tong[n, u] = tổng_j log P(x_j | ô u, c), kể cả j là chính biến chứa u
            ra.append(self.cha_[c][V] + tong[hang, V] - np.diag(self.L_[c])[V])
        return *ra, V

    def transform(self, X):
        *cap, V = self._diem(X)
        ra = []
        for S in cap:
            S = np.where(self.du_[V], S, -np.inf)
            m = S.max(axis=1, keepdims=True)
            ra.append(m[:, 0] + np.log(np.exp(S - m).sum(axis=1)))
        return (ra[1] - ra[0])[:, None]


class Spode(Aode):
    """Như AODE nhưng giữ riêng log tỷ số của từng mô hình một cha, để đầu ra học trọng số cho từng cha."""

    def transform(self, X):
        a, b, _ = self._diem(X)
        return b - a


class CapCha:
    """Mỗi cột là log tỷ số của một mô hình mà cha là một CẶP biến: P(x_i, x_j | c) tích_k P(x_k | x_i, x_j, c), k khác i, j.

    Cặp được chọn như CapBien. Ít khoảng (mặc định 4) vì mỗi cặp có tới 16 ô.
    """

    tuong_tac = False

    def __init__(self, m=30, so_khoang=4, kappa=30.0):
        self.m, self.so_khoang, self.kappa = m, so_khoang, kappa

    def _ma_cap(self, M):
        return [M[:, i] * self.ma.k[j] + M[:, j] for i, j in self.cap_]

    def fit(self, X, y, s):
        c = CapBien(self.m, self.so_khoang).fit(X, y, s)
        self.ma, self.cap_ = c.ma, c.cap_
        a, M = self.ma, self.ma.transform(X)
        n, U = np.bincount(y, weights=s), self._ma_cap(M)
        self.L_, rieng = [0.0] * len(U), []
        for lop, dau in ((1, 1.0), (0, -1.0)):
            t = y == lop
            B = a.one_hot(M[t], s[t])
            bien = (B.sum(axis=0) + 1) / (n[lop] + np.repeat(a.k, a.k))
            goc = []
            for q, (i, j) in enumerate(self.cap_):
                so_o = a.k[i] * a.k[j]
                C = np.eye(so_o)[U[q][t]].T @ B
                nu = np.bincount(U[q][t], weights=s[t], minlength=so_o)
                L = np.log((C + self.kappa * bien) / (nu[:, None] + self.kappa))
                L[:, a.dau[i]:a.dau[i + 1]] = L[:, a.dau[j]:a.dau[j + 1]] = 0
                self.L_[q] = self.L_[q] + dau * L
                goc.append(np.log((nu + 1) / (n[lop] + so_o)))
            rieng.append(goc)
        self.g_ = [p - q for p, q in zip(*rieng)]
        return self

    def transform(self, X):
        M = self.ma.transform(X)
        B = self.ma.one_hot(M)
        return np.column_stack([g[u] + np.einsum("ij,ij->i", B, L[u]) for u, g, L in zip(self._ma_cap(M), self.g_, self.L_)])


# ---------- Mô hình ----------
def trong_so_tuoi(ngay, tau):
    """exp(-(tuổi so với bài mới nhất) / tau), chuẩn hóa trung bình 1. ngay là timedelta: số lớn là bài cũ."""
    if tau is None:
        return np.ones(len(ngay))
    s = np.exp(-(ngay - ngay.min()) / tau)
    return s / s.mean()


class MoHinh:
    """Ghép các khối rồi học đầu ra. cac_khoi: danh sách hàm tạo khối; khối đầu kéo về 1/T.

    co_dinh_cap: chọn các cặp của CapBien một lần trên cả phần học rồi giữ nguyên ở mọi fold trong. Mặc định False là
    cách chạy của report/27, ở đó mỗi fold trong tự chọn cặp nên các cột tương tác không khớp nhau (xem report/29).
    """

    def __init__(self, cac_khoi, dau="trong_so", tau=None, luoi=LUOI, co_dinh_cap=False):
        self.cac_khoi, self.dau, self.tau, self.luoi, self.co_dinh_cap = cac_khoi, dau, tau, luoi, co_dinh_cap

    def _hoc(self, X, y, s, mau=None):
        ks = [t() for t in self.cac_khoi]
        for k, m in zip(ks, mau or []):
            if isinstance(k, CapBien):
                k.co_dinh = m.cap_
        return [k.fit(X, y, s) for k in ks]

    def fit(self, X, y, ngay):
        v, s = y.to_numpy(), trong_so_tuoi(np.asarray(ngay, dtype=np.float64), self.tau)
        trong, F = fold_trong(X, y), None
        mau = self._hoc(X, v, s) if self.co_dinh_cap else None
        for hoc, kd in trong:
            f = np.column_stack([k.transform(X.iloc[kd]) for k in self._hoc(X.iloc[hoc], v[hoc], s[hoc], mau)])
            F = np.empty((len(X), f.shape[1])) if F is None else F
            F[kd] = f
        self.khoi_ = mau or self._hoc(X, v, s)
        cot_tt = np.concatenate([np.full(k.transform(X.iloc[:2]).shape[1], k.tuong_tac) for k in self.khoi_])
        goc = F[:, ~cot_tt].sum(axis=1)
        b0 = np.log(s[v == 1].sum() / s[v == 0].sum())
        self.T_ = nhiet_do(goc + b0, v, s)
        self.dich_ = np.where(cot_tt, 0.0, 1 / self.T_)
        v0 = np.append(self.dich_, b0 / self.T_)
        self.lam_ = np.nan
        self.v_ = v0
        if self.dau == "trong_so":
            J = np.zeros(len(self.luoi))
            for hoc, kd in trong:
                w = v0
                for j, lam in enumerate(self.luoi):  # từ phạt mạnh đến nhẹ, khởi động từ nghiệm trước
                    w = newton(F[hoc], v[hoc], s[hoc], np.full(len(cot_tt), lam), self.dich_, w, dung_sai=1e-5)
                    J[j] += mat_mat_ts(F[kd] @ w[:-1] + w[-1], v[kd], s[kd]) * s[kd].sum()
            self.lam_ = self.luoi[int(np.argmin(J))]
            self.v_ = newton(F, v, s, np.full(len(cot_tt), self.lam_), self.dich_, v0)
        return self

    def log_odds(self, X):
        return np.column_stack([k.transform(X) for k in self.khoi_]) @ self.v_[:-1] + self.v_[-1]

    def log_xac_suat(self, X):
        return log_p_tu_log_odds(self.log_odds(X))


class MoHinhTheoO:
    """Mỗi ô của mỗi biến có hệ số riêng, bị kéo về log tỷ số của Naive Bayes chia T (và các cặp nếu có).

    lam lớn: Naive Bayes + Temperature Scaling. lam nhỏ: hồi quy logistic trên các ô. Đích được tính trong phần học của
    từng fold trong, nên việc chọn lam không dùng nhãn của phần chấm.
    """

    def __init__(self, so_khoang=10, m=0, tau=None, luoi=LUOI[2::2]):
        self.so_khoang, self.m, self.tau, self.luoi = so_khoang, m, tau, luoi

    def _thiet_ke(self, khoi, cap, X):
        B = khoi.ma.one_hot(khoi.ma.transform(X))
        return B if cap is None else np.column_stack([B, cap.transform(X)])

    def _nen(self, X, v, s, T):
        khoi = DonBien(self.so_khoang).fit(X, v, s)
        cap = CapBien(self.m).fit(X, v, s) if self.m else None
        b0 = np.log(s[v == 1].sum() / s[v == 0].sum())
        dich = np.concatenate([*khoi.r_, np.zeros(len(cap.cap_) if cap else 0)]) / T
        return khoi, cap, dich, np.append(dich, b0 / T)

    def fit(self, X, y, ngay):
        v, s = y.to_numpy(), trong_so_tuoi(np.asarray(ngay, dtype=np.float64), self.tau)
        self.T_ = MoHinh([lambda: DonBien(self.so_khoang)], "nhiet_do", self.tau).fit(X, y, ngay).T_
        J = np.zeros(len(self.luoi))
        for hoc, kd in fold_trong(X, y):
            khoi, cap, dich, w = self._nen(X.iloc[hoc], v[hoc], s[hoc], self.T_)
            A, K = self._thiet_ke(khoi, cap, X.iloc[hoc]), self._thiet_ke(khoi, cap, X.iloc[kd])
            for j, lam in enumerate(self.luoi):
                w = newton(A, v[hoc], s[hoc], np.full(len(dich), lam), dich, w)
                J[j] += mat_mat_ts(K @ w[:-1] + w[-1], v[kd], s[kd]) * s[kd].sum()
        self.lam_ = self.luoi[int(np.argmin(J))]
        self.nen_ = khoi, cap, dich, w = self._nen(X, v, s, self.T_)
        self.v_ = newton(self._thiet_ke(khoi, cap, X), v, s, np.full(len(dich), self.lam_), dich, w)
        return self

    def log_odds(self, X):
        return self._thiet_ke(self.nen_[0], self.nen_[1], X) @ self.v_[:-1] + self.v_[-1]

    def log_xac_suat(self, X):
        return log_p_tu_log_odds(self.log_odds(X))


class TapHop:
    """Trung bình log-odds của nhiều mô hình, mỗi mô hình thấy một tập biến con ngẫu nhiên và một số khoảng SPODE ngẫu nhiên."""

    def __init__(self, so_mo_hinh=10, ty_le_bien=0.6, khoang=(3, 5, 8, 12), nen=20, seed=42, luoi=LUOI[2::2]):
        self.so_mo_hinh, self.ty_le_bien, self.khoang, self.nen, self.seed, self.luoi = so_mo_hinh, ty_le_bien, khoang, nen, seed, luoi

    def fit(self, X, y, ngay):
        g, d = np.random.default_rng(self.seed), X.shape[1]
        self.con_ = []
        for i in range(self.so_mo_hinh):
            cot = X.columns[np.sort(g.choice(d, round(self.ty_le_bien * d), replace=False))]
            k = self.khoang[i % len(self.khoang)]
            m = MoHinh([lambda: DonBien(self.nen), lambda k=k: Spode(k)], luoi=self.luoi).fit(X[cot], y, ngay)
            self.con_.append((cot, m))
        return self

    def log_odds(self, X):
        return np.mean([m.log_odds(X[cot]) for cot, m in self.con_], axis=0)

    def log_xac_suat(self, X):
        return log_p_tu_log_odds(self.log_odds(X))


# ---------- Thứ hạng so với các bài gần đó ----------
def hang_gan_day(X, ngay, cot, cua_so=60, it_nhat=200):
    """Với mỗi biến trong cot: tỷ lệ bài đăng TRƯỚC đó trong cua_so ngày có giá trị nhỏ hơn (bằng nhau tính nửa).

    Không dùng nhãn và không nhìn bài cùng ngày hay mới hơn, nên tính được lúc đăng. Ít hơn it_nhat bài thì lấy it_nhat
    bài trước gần nhất; không đủ nữa (những ngày đầu tiên) thì đặt 0,5. ngay là timedelta: số lớn là bài cũ.
    """
    t = -np.asarray(ngay, dtype=np.float64)
    thu_tu = np.argsort(t, kind="stable")
    ts, V, ra = t[thu_tu], X[cot].to_numpy(dtype=np.float64)[thu_tu], np.full((len(X), len(cot)), 0.5)
    for moc in np.unique(ts):
        a, b = np.searchsorted(ts, [moc - cua_so, moc])
        a = min(a, b - it_nhat)
        if a >= 0:
            c = np.searchsorted(ts, moc, side="right")
            for j in range(len(cot)):
                q = np.sort(V[a:b, j])
                ra[b:c, j] = (np.searchsorted(q, V[b:c, j], "left") + np.searchsorted(q, V[b:c, j], "right")) / (2 * (b - a))
    kq = np.empty_like(ra)
    kq[thu_tu] = ra
    return kq


def dem_gan_day(ngay, nhom, cua_so=7):
    """Hai cột: số bài, và số bài cùng nhóm, đăng trong cua_so ngày TRƯỚC ngày của từng bài."""
    t, nhom, ra = -np.asarray(ngay, dtype=np.float64), np.asarray(nhom), []
    for g in (np.zeros(len(t), dtype=int), nhom):
        cot = np.empty(len(t))
        for v in np.unique(g):
            i = np.flatnonzero(g == v)
            ts = np.sort(t[i])
            cot[i] = np.searchsorted(ts, t[i]) - np.searchsorted(ts, t[i] - cua_so)
        ra.append(cot)
    return np.column_stack(ra)


# ---------- Chỉnh tỷ lệ lớp ----------
def ty_le_gan_day(ngay_cham, ngay_hoc, y_hoc, cua_so=60, it_nhat=200):
    """Tỷ lệ Popular của các bài HỌC đăng trong cua_so ngày trước từng bài chấm; thiếu thì lấy it_nhat bài học trước gần nhất.

    Bài chấm ở quá đầu dữ liệu (không đủ it_nhat bài học đăng trước) thì trả về 1/2.
    """
    t = -np.asarray(ngay_hoc, dtype=np.float64)
    thu_tu = np.argsort(t, kind="stable")
    ts, tong = t[thu_tu], np.concatenate([[0], np.cumsum(np.asarray(y_hoc)[thu_tu])])
    moc = -np.asarray(ngay_cham, dtype=np.float64)
    b = np.searchsorted(ts, moc)
    a = np.minimum(np.searchsorted(ts, moc - cua_so), b - it_nhat)
    du = a >= 0
    return np.where(du, (tong[b] - tong[np.maximum(a, 0)] + 1) / (b - np.maximum(a, 0) + 2), 0.5)


def ty_le_nen(z, pi, nen=0.5):
    """Dời z từ tỷ lệ Popular lúc học pi về tỷ lệ nền (mặc định 1/2, vì ngưỡng 1.400 là trung vị số chia sẻ)."""
    return z - np.log(pi / (1 - pi)) + np.log(nen / (1 - nen))


def em_ty_le(z, pi, so_lan=500, dung_sai=1e-8):
    """(z mới, pi mới): ước lượng tỷ lệ Popular của một LÔ bài chưa có nhãn bằng EM, rồi dời z cho khớp.

    Giả định chỉ tỷ lệ lớp thay đổi, còn P(x | lớp) giữ nguyên. pi: tỷ lệ Popular lúc học. Cần cả lô cùng lúc.
    """
    a0 = np.log(pi / (1 - pi))
    moi = pi
    for _ in range(so_lan):
        cu, zm = moi, z + np.log(moi / (1 - moi)) - a0
        moi = float(np.clip(np.exp(-np.logaddexp(0, -zm)).mean(), 1e-4, 1 - 1e-4))
        if abs(moi - cu) < dung_sai:
            break
    return z + np.log(moi / (1 - moi)) - a0, moi
