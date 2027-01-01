"""Các bản Naive Bayes dùng thêm thông tin từ dữ liệu: số lượt chia sẻ của phần học, kênh, url (report/28). Khám phá."""

import numpy as np
import pandas as pd

from calibration import MIEN_LOG_T, fold_trong, log_p_tu_log_odds
from optimization import brent_co_chan
from research_nb import CapBien, DonBien, KAPPA, MaHoa, mat_mat_ts, newton, nhiet_do

NGUONG = 1400
TROI = ("kw_min_min", "kw_max_max", "kw_max_avg", "kw_avg_max")


# ---------- Nhãn ----------
class NhanKhac:
    """Bọc một khối của research_nb để nó đếm bằng nhãn mềm hoặc bỏ bài sát ngưỡng; chỉ tra shares của bài được học.

    kieu "mem": P(Popular) của bài = sigmoid(ln(shares / 1.400) / do_rong). kieu "bo": bỏ bài có |ln(shares / 1.400)| < do_rong.
    """

    def __init__(self, tao, shares, kieu, do_rong, nguong=NGUONG):
        self.k, self.shares, self.kieu, self.do_rong, self.nguong = tao(), shares, kieu, do_rong, nguong
        self.tuong_tac = self.k.tuong_tac

    def fit(self, X, y, s):
        u = np.log(self.shares.loc[X.index].to_numpy() / self.nguong)
        if self.kieu == "bo":
            giu = np.abs(u) >= self.do_rong
            self.k.fit(X[giu], y[giu], s[giu])
        else:
            q, n = 1 / (1 + np.exp(-u / self.do_rong)), len(y)
            self.k.fit(pd.concat([X, X]), np.repeat([1, 0], n), np.concatenate([s * q, s * (1 - q)]))
        return self

    def transform(self, X):
        return self.k.transform(X)


# ---------- Ghép biến ----------
class BienGhep:
    """Ghép hai biến thành MỘT biến phân loại: f = log P(x_i, x_j | 1) / P(x_i, x_j | 0) (semi-naive Bayes).

    m cặp tương tác mạnh nhất, hoặc m cặp trùng thông tin nhất nếu trung_lap. Bảng hai chiều làm trơn như CapBien.
    """

    tuong_tac = False

    def __init__(self, m=40, so_khoang=5, trung_lap=False):
        self.c, self.d = CapBien(m, so_khoang, trung_lap), DonBien(so_khoang)

    def fit(self, X, y, s):
        self.c.fit(X, y, s)
        self.d.fit(X, y, s)
        return self

    def transform(self, X):
        R = self.d.transform(X)
        return self.c.transform(X) + np.column_stack([R[:, i] + R[:, j] for i, j in self.c.cap_])


class Kho:
    """Nối cột của nhiều khối thành một kho ứng viên cho bước chọn."""

    tuong_tac = False

    def __init__(self, *tao):
        self.ks = [t() for t in tao]

    def fit(self, X, y, s):
        for k in self.ks:
            k.fit(X, y, s)
        return self

    def transform(self, X):
        return np.column_stack([k.transform(X) for k in self.ks])


# ---------- Chọn tập biến ----------
def chon_tung_buoc(F, y, toi_thieu=2e-5, duong=None):
    """Chỉ số các cột được chọn: tham lam tiến, cực tiểu hóa Log Loss của a * tổng các cột đã chọn + b.

    Ở mỗi bước, a và b của mọi ứng viên được tìm cùng lúc bằng Newton hai ẩn. Bước đầu xuất phát từ a = 0 để không tràn
    số khi điểm rất lớn; các bước sau xuất phát từ nghiệm trước. Dừng khi Log Loss giảm ít hơn toi_thieu.
    """
    F, y = np.asarray(F, dtype=np.float32), np.asarray(y, dtype=np.float32)[:, None]
    n, d = F.shape
    con, chon, tong, truoc = list(range(d)), [], np.zeros((n, 1), dtype=np.float32), np.inf
    a, b = 0.0, float(np.log(y.mean() / (1 - y.mean())))
    while con:
        Z = tong + F[:, con]
        A, B = np.full(len(con), a, dtype=np.float32), np.full(len(con), b, dtype=np.float32)
        for _ in range(8 if not chon else 3):
            p = 1 / (1 + np.exp(-(A * Z + B)))
            r, w = p - y, p * (1 - p)
            wZ = w * Z
            g1, g0, h11, h10, h00 = (r * Z).mean(0), r.mean(0), (wZ * Z).mean(0) + 1e-9, wZ.mean(0), w.mean(0)
            det = np.maximum(h11 * h00 - h10 ** 2, 1e-12)
            A, B = A - (h00 * g1 - h10 * g0) / det, B - (h11 * g0 - h10 * g1) / det
        z = A * Z + B
        J = (np.logaddexp(0, z) - y * z).mean(0, dtype=np.float64)
        k = int(np.argmin(np.where(A > 0, J, np.inf)))
        if not J[k] < truoc - toi_thieu:
            break
        truoc, a, b, tong = J[k], float(A[k]), float(B[k]), Z[:, [k]]
        chon.append(con.pop(k))
        if duong is not None:
            duong.append(float(J[k]))
    return np.array(chon)


def cac_khoi_ghep(khoi):
    """Các khối BienGhep nằm trong một khối, theo thứ tự cố định."""
    if isinstance(khoi, NhanKhac):
        return cac_khoi_ghep(khoi.k)
    if isinstance(khoi, Kho):
        return [g for k in khoi.ks for g in cac_khoi_ghep(k)]
    return [khoi] if isinstance(khoi, BienGhep) else []


def co_dinh_cap(khoi, mau):
    """Ấn định danh sách cặp của khoi theo mau đã học, để cột thứ q là cùng một cặp ở mọi fold trong."""
    for k, m in zip(cac_khoi_ghep(khoi), cac_khoi_ghep(mau)):
        k.c.co_dinh = m.c.cap_


def bien_cua_cot(khoi, ten):
    """Tập biến gốc của từng cột mà một khối sinh ra."""
    if isinstance(khoi, NhanKhac):
        return bien_cua_cot(khoi.k, ten)
    if isinstance(khoi, Kho):
        return [b for k in khoi.ks for b in bien_cua_cot(k, ten)]
    if isinstance(khoi, BienGhep):
        return [{ten[i], ten[j]} for i, j in khoi.c.cap_]
    return [{t} for t in ten]


def chon_phan_hoach(F, y, nhom, toi_thieu=2e-5, max_buoc=150):
    """Như chon_tung_buoc nhưng mỗi biến gốc chỉ nằm trong một cột được giữ: thêm cột nào thì thay mọi cột trùng biến với nó."""
    F, yc = np.asarray(F, dtype=np.float32), np.asarray(y, dtype=np.float32)[:, None]
    p = F.shape[1]
    trung = np.array([[bool(a & b) for b in nhom] for a in nhom], dtype=np.float32)
    giu, tong, truoc = np.zeros(p, dtype=bool), np.zeros((len(F), 1), dtype=np.float32), np.inf
    a, b = 0.0, float(np.log(yc.mean() / (1 - yc.mean())))
    for buoc in range(max_buoc):
        con = np.flatnonzero(~giu)
        Z = tong + F[:, con]
        if giu.any():
            Z -= F[:, giu] @ trung[np.ix_(giu, con)]
        A, B = np.full(len(con), a, dtype=np.float32), np.full(len(con), b, dtype=np.float32)
        for _ in range(8 if buoc == 0 else 4):
            q = 1 / (1 + np.exp(-(A * Z + B)))
            r, w = q - yc, q * (1 - q)
            wZ = w * Z
            g1, g0, h11, h10, h00 = (r * Z).mean(0), r.mean(0), (wZ * Z).mean(0) + 1e-9, wZ.mean(0), w.mean(0)
            det = np.maximum(h11 * h00 - h10 ** 2, 1e-12)
            A, B = A - (h00 * g1 - h10 * g0) / det, B - (h11 * g0 - h10 * g1) / det
        z = A * Z + B
        J = (np.logaddexp(0, z) - yc * z).mean(0, dtype=np.float64)
        k = int(np.argmin(np.where(A > 0, J, np.inf)))
        if not J[k] < truoc - toi_thieu:
            break
        giu[trung[con[k]] > 0] = False
        giu[con[k]] = True
        truoc, a, b, tong = J[k], float(A[k]), float(B[k]), Z[:, [k]]
    return np.flatnonzero(giu)


class NBChonBien:
    """Naive Bayes trên tập cột được chọn từng bước; mọi cột có chung hệ số 1/T. Cột được chọn và T học từ điểm ngoài fold."""

    def __init__(self, tao_khoi, phan_hoach=False):
        self.tao, self.phan_hoach = tao_khoi, phan_hoach

    def _ngoai_fold(self, X, y, v, s):
        F = None
        for hoc, kd in fold_trong(X, y):
            k = self.tao()
            co_dinh_cap(k, self.khoi_)
            f = k.fit(X.iloc[hoc], v[hoc], s[hoc]).transform(X.iloc[kd])
            F = np.empty((len(X), f.shape[1])) if F is None else F
            F[kd] = f
        return F

    def fit(self, X, y, ngay):
        v, s = y.to_numpy(), np.ones(len(y))
        self.khoi_ = self.tao().fit(X, v, s)
        F = self._ngoai_fold(X, y, v, s)
        self.duong_ = []  # Log Loss ngoài fold sau từng bước chọn
        self.bien_ = bien_cua_cot(self.khoi_, list(X.columns)) if self.phan_hoach else None
        self.chon_ = chon_phan_hoach(F, v, self.bien_) if self.phan_hoach else chon_tung_buoc(F, v, duong=self.duong_)
        self.b0_ = np.log(v.mean() / (1 - v.mean()))
        z = F[:, self.chon_].sum(axis=1) + self.b0_
        self.T_ = nhiet_do(z, v, s)
        self.z_ngoai_ = z / self.T_  # log-odds ngoài fold của chính bài học
        return self

    def log_odds(self, X):
        return (self.khoi_.transform(X)[:, self.chon_].sum(axis=1) + self.b0_) / self.T_

    def log_xac_suat(self, X):
        return log_p_tu_log_odds(self.log_odds(X))


class NBNhieuNguong:
    """Trung bình log-odds của NB chọn biến học với nhiều ngưỡng chia sẻ, rồi w * z + b học ngoài fold theo nhãn 1.400."""

    def __init__(self, tao_khoi, shares, nguong, do_rong=0.35):
        self.tao, self.shares, self.nguong, self.do_rong = tao_khoi, shares, nguong, do_rong

    def fit(self, X, y, ngay):
        sh = self.shares.loc[X.index]
        self.m_ = [NBChonBien(lambda t=t: NhanKhac(self.tao, self.shares, "bo", self.do_rong, t)).fit(X, (sh >= t).astype(y.dtype), ngay) for t in self.nguong]
        self.w_, self.b_ = _hoi_quy(np.column_stack([np.mean([m.z_ngoai_ for m in self.m_], axis=0)]), y)
        return self

    def log_odds(self, X):
        return self.w_[0] * np.mean([m.log_odds(X) for m in self.m_], axis=0) + self.b_


def _hoi_quy(F, y):
    v = newton(F, y.to_numpy(), np.ones(len(y)), np.full(F.shape[1], 1e-6), np.zeros(F.shape[1]), np.zeros(F.shape[1] + 1))
    return v[:-1], v[-1]


class ChiVung:
    """Chỉ học những bài có shares trong [duoi, tren); chấm được mọi bài."""

    def __init__(self, tao, shares, duoi=1000, tren=2000):
        self.tao, self.shares, self.duoi, self.tren = tao, shares, duoi, tren

    def fit(self, X, y, ngay):
        k = self.shares.loc[X.index].between(self.duoi, self.tren, inclusive="left").to_numpy()
        self.m_ = self.tao().fit(X[k], y[k], ngay[k])
        return self

    def log_odds(self, X):
        return self.m_.log_odds(X)


class ChungVaVung:
    """w1 * log-odds của mô hình chung + w2 * log-odds của mô hình vùng + b; hệ số học từ điểm ngoài fold."""

    def __init__(self, tao_chung, tao_vung):
        self.tao_chung, self.tao_vung = tao_chung, tao_vung

    def fit(self, X, y, ngay):
        zv = np.empty(len(y))
        for hoc, kd in fold_trong(X, y):
            zv[kd] = self.tao_vung().fit(X.iloc[hoc], y.iloc[hoc], ngay.iloc[hoc]).log_odds(X.iloc[kd])
        self.c_, self.v_ = self.tao_chung().fit(X, y, ngay), self.tao_vung().fit(X, y, ngay)
        self.w_, self.b_ = _hoi_quy(np.column_stack([self.c_.z_ngoai_, zv]), y)
        return self

    def log_odds(self, X):
        return self.w_[0] * self.c_.log_odds(X) + self.w_[1] * self.v_.log_odds(X) + self.b_


class NBTanSuat(NBChonBien):
    """Chọn biến trên so_lan mẫu con (ty_le số bài, không hoàn lại); mỗi cột nhân với tần suất nó được chọn, rồi một T chung.

    Trọng số là tần suất chọn, không phải hệ số được tối ưu theo nhãn.
    """

    def __init__(self, tao_khoi, so_lan=10, ty_le=0.5, seed=42):
        super().__init__(tao_khoi)
        self.so_lan, self.ty_le, self.seed = so_lan, ty_le, seed

    def fit(self, X, y, ngay):
        v, s = y.to_numpy(), np.ones(len(y))
        self.khoi_ = self.tao().fit(X, v, s)
        F, g = self._ngoai_fold(X, y, v, s), np.random.default_rng(self.seed)
        self.w_ = np.zeros(F.shape[1])
        for _ in range(self.so_lan):
            i = np.sort(g.permutation(len(v))[:round(self.ty_le * len(v))])
            self.w_[chon_tung_buoc(F[i], v[i])] += 1 / self.so_lan
        self.b0_ = np.log(v.mean() / (1 - v.mean()))
        self.T_ = nhiet_do(F @ self.w_ + self.b0_, v, s)
        return self

    def log_odds(self, X):
        return (self.khoi_.transform(X) @ self.w_ + self.b0_) / self.T_


# ---------- Lớp con ----------
class DiemLopCon:
    """log P(k) + tổng_i log P(x_i | k) cho 2m lớp con: mỗi lớp thật chia thành m phần đều theo shares."""

    def __init__(self, shares, m, so_khoang=10):
        self.shares, self.m, self.so_khoang = shares, m, so_khoang

    def fit(self, X, y):
        u = self.shares.loc[X.index].to_numpy()
        lop = np.empty(len(y), dtype=int)
        for c in (0, 1):
            t = y == c
            moc = np.quantile(u[t], np.arange(1, self.m) / self.m)
            lop[t] = c * self.m + np.searchsorted(moc, u[t], side="left")
        K = 2 * self.m
        self.ma = a = MaHoa(self.so_khoang).fit(X)
        C = np.eye(K)[lop].T @ a.one_hot(a.transform(X))
        n = np.bincount(lop, minlength=K)
        self.lp_ = np.log(C + 1) - np.log(n[:, None] + np.repeat(a.k, a.k))
        self.tn_ = np.log((n + 1) / (n.sum() + K))
        return self

    def diem(self, X):
        return self.ma.one_hot(self.ma.transform(X)) @ self.lp_.T + self.tn_


class NBLopCon:
    """Naive Bayes nhiều lớp con: z = lse(điểm các lớp con Popular / T) - lse(điểm các lớp con Unpopular / T). T học ngoài fold."""

    def __init__(self, shares, m, so_khoang=10):
        self.tao, self.m = lambda: DiemLopCon(shares, m, so_khoang), m

    def _z(self, S, T):
        return np.logaddexp.reduce(S[:, self.m:] / T, axis=1) - np.logaddexp.reduce(S[:, :self.m] / T, axis=1)

    def fit(self, X, y, ngay):
        v, S = y.to_numpy(), np.empty((len(X), 2 * self.m))
        for hoc, kd in fold_trong(X, y):
            S[kd] = self.tao().fit(X.iloc[hoc], v[hoc]).diem(X.iloc[kd])
        s = np.ones(len(v))
        self.T_ = 10.0 ** brent_co_chan(lambda t: mat_mat_ts(self._z(S, 10.0 ** t), v, s), *MIEN_LOG_T, 1e-3).x
        self.d_ = self.tao().fit(X, v)
        return self

    def log_odds(self, X):
        return self._z(self.d_.diem(X), self.T_)

    def log_xac_suat(self, X):
        return log_p_tu_log_odds(self.log_odds(X))


class KhoiLopCon:
    """Điểm các lớp con (trừ lớp con đầu) làm cột cho đầu ra có trọng số."""

    tuong_tac = True

    def __init__(self, shares, m, so_khoang=10):
        self.d = DiemLopCon(shares, m, so_khoang)

    def fit(self, X, y, s):
        self.d.fit(X, y)
        return self

    def transform(self, X):
        S = self.d.diem(X)
        return (S[:, 1:] - S[:, :1]) / X.shape[1]


# ---------- Phụ thuộc kênh ----------
class KenhCha:
    """log P(kênh|1)/P(kênh|0) và log P(x_i|kênh,1)/P(x_i|kênh,0); làm trơn P(x_i|kênh,c) về P(x_i|c) bằng kappa bài giả."""

    tuong_tac = False

    def __init__(self, so_khoang=10, kappa=KAPPA):
        self.so_khoang, self.kappa = so_khoang, kappa

    @staticmethod
    def kenh(X):
        return X[[c for c in X if c.startswith("data_channel_is_")]].to_numpy().astype(int) @ np.arange(1, 7)

    @staticmethod
    def _con(X):
        return X[[c for c in X if not c.startswith("data_channel_is_")]]

    def fit(self, X, y, s):
        g, Z = self.kenh(X), self._con(X)
        self.ma = a = MaHoa(self.so_khoang).fit(Z)
        B, k = a.one_hot(a.transform(Z), s), np.repeat(a.k, a.k)
        self.L_, self.g_ = 0.0, 0.0
        for c, dau in ((1, 1.0), (0, -1.0)):
            t = y == c
            n, G = s[t].sum(), np.eye(7)[g[t]]
            bien, ng = (B[t].sum(axis=0) + 1) / (n + k), G.T @ s[t]
            self.L_ = self.L_ + dau * np.log((G.T @ B[t] + self.kappa * bien) / (ng[:, None] + self.kappa))
            self.g_ = self.g_ + dau * np.log((ng + 1) / (n + 7))
        return self

    def transform(self, X):
        g, V = self.kenh(X), self.ma.transform(self._con(X)) + self.ma.dau[:-1]
        return np.column_stack([self.g_[g], self.L_[g[:, None], V]])


# ---------- Biến mới ----------
def bien_ty_le(X):
    """Biến suy từ 58 biến gốc. Đuôi _hang để được rời rạc hóa như biến số."""
    f = lambda c: X[c].to_numpy(dtype=np.float64)  # noqa: E731
    return pd.DataFrame({
        "anh_tren_tu_hang": f("num_imgs") / (f("n_tokens_content") + 1), "lien_ket_tren_tu_hang": f("num_hrefs") / (f("n_tokens_content") + 1),
        "lien_ket_noi_bo_hang": f("num_self_hrefs") / (f("num_hrefs") + 1), "anh_va_video_hang": f("num_imgs") + f("num_videos"),
        "bai_dan_chenh_hang": np.log((f("self_reference_max_shares") + 1) / (f("self_reference_min_shares") + 1)),
        "tu_khoa_chenh_hang": f("kw_avg_avg") / (f("kw_max_avg") + 1),
        "tu_khoa_so_bai_dan_hang": np.log((f("kw_avg_avg") + 1) / (f("self_reference_avg_sharess") + 1))}, X.index)


def bien_lich(url):
    """Tháng và ngày trong tháng, lấy từ đường dẫn .../năm/tháng/ngày/tiêu-đề/."""
    p = url.str.extract(r"/\d{4}/(\d\d)/(\d\d)/").astype(float)
    return p.set_axis(["thang_hang", "ngay_trong_thang_hang"], axis=1)


def bien_tieu_de(url):
    """Dấu hiệu đơn giản của tiêu đề: có chữ số, từ hỏi, 'you', 'video', và độ dài tính bằng ký tự."""
    t = "-" + url.str.rstrip("/").str.rsplit("/", n=1).str[-1].str.lower() + "-"
    ra = pd.DataFrame({ten: t.str.contains(mau, regex=True).astype(int) for ten, mau in (
        ("td_chu_so", r"-\d+-"), ("td_hoi", "-(?:how|why|what|who|when)-"), ("td_ban", "-(?:you|your)-"), ("td_video", "-(?:video|watch)-"))})
    return ra.assign(td_dai_hang=t.str.len().astype(float))
