"""Ổn định số: tích trực tiếp so với Log-Sum-Exp (đề cương 4.3), mã N1 và N2.

Hai cách nhận CÙNG tham số; thừa số P(x_i|c) (hoặc log của nó) tính ở float64 rồi ép về kiểu đang
xét, nên không đo sai số của khâu ước lượng. Với Gaussian, một số mật độ đã về 0 ngay khi tính hoặc
khi ép kiểu, trước bước nhân; các bài đó được đếm riêng (trong_do_mot_thua_so_da_bang_0).

Underflow của một bài: ít nhất một lớp có tích bằng 0 trong khi điểm log hữu hạn, tức giá trị đúng
khác 0. Khi cả hai lớp đều bằng 0 thì chuẩn hóa là 0/0 và không có quyết định; để vẫn gán được nhãn,
dùng quy ước chung của đề tài: hai điểm bằng nhau thì chọn Popular.

Dưới chuẩn: 0 < tích < số chuẩn nhỏ nhất của kiểu (khoảng 1,2e-38 với float32). Tích khác 0 nhưng chỉ
còn một phần chữ số có nghĩa, nên "không bằng 0" chưa đủ để coi là chính xác.

Chạy: docker compose run --rm lab python src/run_stability.py
Sinh: results/on_dinh_so/ (chỉ dùng train; N2 dùng dữ liệu tổng hợp)
"""

import mpmath
import numpy as np
import pandas as pd
from scipy.stats import chi2, ncx2

from categorical_nb import QuyTrinhPhanLoai
from data import GOC_REPO, ghi_csv
from eda import CHU, MAU, plt, so_vn  # eda đặt backend Agg và kiểu hình chung
from evaluation import chi_so, doc_train_cv
from numerical import (CHU_SO_MPMATH, KIEU_SO, chuan_hoa_tich, cong_log, diem_mpmath, log_nho_nhat,
                       log_softmax, log_softmax_mpmath, tich_truc_tiep)
from run_gaussian import tao as tao_gaussian
from split import SEED

THU_MUC_KET_QUA = GOC_REPO / "results" / "on_dinh_so"
MO_HINH = {"M1": lambda: tao_gaussian("M1"), "M3": lambda: tao_gaussian("M3"),
           "M6_3": lambda: QuyTrinhPhanLoai("equal_frequency", 3),
           "M6_10": lambda: QuyTrinhPhanLoai("equal_frequency", 10)}
SO_MAU_MPMATH = 500

D_KE_HOACH = (58, 100, 200, 500, 1000, 5000)
D_THEM = (40, 65, 70, 75, 80, 90, 450, 475, 525, 550, 600)  # làm rõ hai vùng chuyển tiếp trên hình
SO_LAN_LAP, SO_MAU_LAP, SO_MAU_MPMATH_N2 = 20, 1000, 100
KHOANG_CACH = 2.0  # khoảng cách giữa hai tâm lớp, giữ nguyên khi d đổi


# ---------- Thừa số của từng mô hình ----------
def thua_so_chuan(X, mu, v):
    """(mật độ, log mật độ) của N(mu_ci, v_ci) tại X; mảng n x d x 2, float64."""
    z2 = (X[:, :, None] - mu.T[None]) ** 2 / v.T[None]
    return np.exp(-z2 / 2) / np.sqrt(2 * np.pi * v.T), -0.5 * (np.log(2 * np.pi * v.T) + z2)


def log_chuan_mpmath(X, mu, v):
    """log mật độ chuẩn bằng mpmath; coi x, mu, v ở float64 là số đúng. Mảng object n x d x 2."""
    with mpmath.workdps(CHU_SO_MPMATH):
        mu, v = (np.vectorize(mpmath.mpf, otypes=[object])(a.T) for a in (mu, v))
        hang_so = np.vectorize(lambda a: mpmath.log(2 * mpmath.pi * a), otypes=[object])(v)
        x = np.vectorize(mpmath.mpf, otypes=[object])(X)[:, :, None]
        return -(hang_so + (x - mu) ** 2 / v) / 2


def tra_bang(bang, M):
    """bang: danh sách d mảng 2 x K_i; M: mã n x d. Trả về mảng n x d x 2."""
    return np.stack([b[:, M[:, i]].T for i, b in enumerate(bang)], axis=1)


class ThuaSo:
    """Thừa số P(x_i|c) của một quy trình đã fit trên các bài X, và bản mpmath của log thừa số."""

    def __init__(self, quy_trinh, X, y_hoc):
        self.n_lop = np.bincount(y_hoc, minlength=2)
        self.tien_nghiem = self.n_lop / self.n_lop.sum()
        self.m = quy_trinh.mo_hinh
        self.phan_loai = isinstance(quy_trinh, QuyTrinhPhanLoai)
        if self.phan_loai:
            self.X = quy_trinh.roi_rac.transform(X).to_numpy()
            self.f = tra_bang(self._bang(lambda tu, mau: tu / mau), self.X)
            self.log_f = tra_bang(self.m.log_p_, self.X)
        else:
            self.X = quy_trinh.tien_xu_ly.transform(X).to_numpy(dtype=np.float64)
            self.f, self.log_f = thua_so_chuan(self.X, self.m.trung_binh_, self.m.phuong_sai_)

    def _bang(self, ham):
        """Áp ham(N_icv + alpha, N_c + alpha K_i) lên từng ô của bảng tần suất."""
        return [ham(d + self.m.alpha, self.n_lop[:, None] + self.m.alpha * k)
                for d, k in zip(self.m.dem_, self.m.k)]

    def diem_mpmath(self, hang):
        """s_c bằng mpmath của các hàng được chọn, tính từ tham số chứ không từ log_f đã làm tròn."""
        with mpmath.workdps(CHU_SO_MPMATH):
            lp = [mpmath.log(mpmath.mpf(int(n)) / int(self.n_lop.sum())) for n in self.n_lop]
            if self.phan_loai:
                log = np.vectorize(lambda a, b: mpmath.log(mpmath.mpf(float(a)) / float(b)), otypes=[object])
                f = tra_bang(self._bang(log), self.X[hang])
            else:
                f = log_chuan_mpmath(self.X[hang], self.m.trung_binh_, self.m.phuong_sai_)
        return diem_mpmath(lp, f)


def hai_cach(tien_nghiem, f, log_f, kieu):
    """Ép thừa số về kiểu đang xét rồi gộp. Trả về (tích trực tiếp q, log hậu nghiệm của Log-Sum-Exp)."""
    with np.errstate(under="ignore"):
        q = tich_truc_tiep(tien_nghiem.astype(kieu), f.astype(kieu))
        lp = log_softmax(cong_log(np.log(tien_nghiem).astype(kieu), log_f.astype(kieu)))
    assert q.dtype == lp.dtype == np.dtype(kieu)
    return q, lp


# ---------- Các phép đo dùng chung cho N1 và N2 ----------
def tich_chuan(q):
    """Bài có tích của MỌI lớp là số chuẩn, tức không bằng 0 và không dưới chuẩn."""
    return (q >= np.finfo(q.dtype).smallest_normal).all(axis=1)


def dem_underflow(q):
    """Tỷ lệ bài theo số lớp có tích bằng 0, tỷ lệ bằng 0 hoặc dưới chuẩn, và số bài có Inf."""
    khong = q == 0
    return {"ty_le_it_nhat_mot_lop": khong.any(axis=1).mean(), "ty_le_ca_hai_lop": khong.all(axis=1).mean(),
            "ty_le_it_nhat_mot_lop_0_hoac_duoi_chuan": (~tich_chuan(q)).mean(),
            "so_bai_nan_sau_chuan_hoa": int(np.isnan(chuan_hoa_tich(q)).any(axis=1).sum()),
            "so_bai_inf": int(np.isinf(q).any(axis=1).sum())}


def so_voi_tham_chieu(q, lp, log_p_dung, p_dung):
    """Sai lệch xác suất Popular và nhãn của hai cách so với mpmath, trên cùng các bài.

    Sai số xác suất của tích trực tiếp chỉ tính ở bài có kết quả; số bài NaN được đếm riêng. Nhãn
    bất đồng tính trên mọi bài, bài NaN nhận nhãn theo quy ước hai điểm bằng nhau. Hai cột cuối chỉ
    xét các bài có tích là số chuẩn ở cả hai lớp, giống nhau cho cả hai cách.
    """
    chuan = tich_chuan(q)
    nhan = log_p_dung[:, 1] >= log_p_dung[:, 0]
    ra = {}
    for ten, p, n in (("tich_truc_tiep", chuan_hoa_tich(q)[:, 1], q[:, 1] >= q[:, 0]),
                      ("log_sum_exp", np.exp(lp[:, 1]), lp[:, 1] >= lp[:, 0])):
        lech = np.abs(p.astype(np.float64) - p_dung[:, 1])
        co = ~np.isnan(lech)
        ra[ten] = {"so_bai": len(p), "so_bai_nan": int((~co).sum()),
                   "sai_so_p_lon_nhat": lech[co].max() if co.any() else np.nan,
                   "sai_so_p_trung_vi": np.median(lech[co]) if co.any() else np.nan,
                   "ty_le_nhan_bat_dong": np.mean(n != nhan), "so_bai_tich_chuan": int(chuan.sum()),
                   "sai_so_p_lon_nhat_khi_tich_chuan": lech[chuan].max() if chuan.any() else np.nan}
    return ra


def macro_f1_nhan(y, nhan):
    return chi_so(y, np.where(np.asarray(nhan)[:, None], [-np.inf, 0.0], [0.0, -np.inf]), True)["macro_f1"]


# ---------- N1: dữ liệu thực ----------
def n1(X, y, cac_fold):
    """Các bảng N1 của bốn mô hình. Phạm vi fold_1 để đối chiếu, 5_fold là kết quả chính thức."""
    uf, loai, sai, nhan_ct, diem = [], [], [], [], {}
    for ma, tao in MO_HINH.items():
        q, lp, s = {k: [] for k in KIEU_SO}, {k: [] for k in KIEU_SO}, []
        thua_0 = {k: [] for k in KIEU_SO}
        for i, (hoc, kd) in enumerate(cac_fold):
            t = ThuaSo(tao().fit(X.iloc[hoc], y.iloc[hoc]), X.iloc[kd], y.iloc[hoc])
            s.append(cong_log(np.log(t.tien_nghiem), t.log_f))
            for k in KIEU_SO:
                a, b = hai_cach(t.tien_nghiem, t.f, t.log_f, k)
                q[k].append(a), lp[k].append(b)
                thua_0[k].append((t.f.astype(k) == 0).any(axis=(1, 2)))
            if i == 0:
                h = np.sort(np.random.default_rng(SEED).choice(len(kd), SO_MAU_MPMATH, replace=False))
                dung = log_softmax_mpmath(t.diem_mpmath(h))
                for k in KIEU_SO:
                    for cach, d in so_voi_tham_chieu(q[k][0][h], lp[k][0][h], *dung).items():
                        sai.append({"mo_hinh": ma, "kieu_so": k.__name__, "cach": cach} | d)
        y_kd = np.concatenate([y.iloc[kd] for _, kd in cac_fold])
        s = np.concatenate(s)
        assert np.isfinite(s).all()  # điểm log hữu hạn nên mọi tích bằng 0 dưới đây đều là underflow
        diem[ma] = s
        nhan_64 = np.concatenate(lp[np.float64])
        nhan_64 = nhan_64[:, 1] >= nhan_64[:, 0]
        for k in KIEU_SO:
            ten = {"mo_hinh": ma, "kieu_so": k.__name__}
            for pham_vi, a in (("fold_1", q[k][0]), ("5_fold", np.concatenate(q[k]))):
                uf.append(ten | {"pham_vi": pham_vi, "so_bai": len(a)} | dem_underflow(a))
            q5, lp5 = np.concatenate(q[k]), np.concatenate(lp[k])
            khong = q5 == 0
            loai.append(ten | {
                "so_bai": len(q5), "tich_bang_0_hoac_duoi_chuan": int((~tich_chuan(q5)).sum()),
                "underflow_cua_tich": int(khong.any(axis=1).sum()),
                "trong_do_mot_thua_so_da_bang_0": int(np.concatenate(thua_0[k]).sum()),
                "hau_nghiem_that_su_qua_nho": int((np.exp(lp5) == 0).any(axis=1).sum()),
                "xac_suat_0_do_mo_hinh": int(np.isneginf(s).any(axis=1).sum())})
            for cach, n in (("tich_truc_tiep", q5[:, 1] >= q5[:, 0]), ("log_sum_exp", lp5[:, 1] >= lp5[:, 0])):
                ro = ~khong.all(axis=1) if cach == "tich_truc_tiep" else np.ones(len(n), bool)
                nhan_ct.append(ten | {
                    "cach": cach, "so_bai_khong_co_quyet_dinh": int((~ro).sum()),
                    "nhan_khac_lse_float64_khi_co_quyet_dinh": int((n != nhan_64)[ro].sum()),
                    "nhan_khac_lse_float64_khi_tich_chuan": int((n != nhan_64)[tich_chuan(q5)].sum()),
                    "nhan_khac_lse_float64_ca_quy_uoc": int((n != nhan_64).sum()),
                    "macro_f1_gop_5_fold": macro_f1_nhan(y_kd, n)})
    return {"n1_underflow": pd.DataFrame(uf), "n1_ba_truong_hop": pd.DataFrame(loai),
            "n1_sai_so_mpmath": pd.DataFrame(sai), "n1_nhan": pd.DataFrame(nhan_ct),
            "n1_diem_log": bang_diem_log(diem)}, diem


def bang_diem_log(diem):
    """Phân vị của điểm log nhỏ hơn trong hai lớp, so với mức về 0 của hai kiểu số."""
    dong = []
    for ma, s in diem.items():
        nho = s.min(axis=1)
        dong.append({"mo_hinh": ma, "nho_nhat": nho.min()} |
                    {f"phan_vi_{p}": np.percentile(nho, p) for p in (1, 50, 99)} |
                    {"lon_nhat": nho.max(), "trung_binh_moi_dac_trung": nho.mean() / 58} |
                    {f"muc_ve_0_{k.__name__}": log_nho_nhat(k) for k in KIEU_SO})
    return pd.DataFrame(dong)


def alpha_bang_0(X, y, cac_fold):
    """Trường hợp thứ ba: không làm trơn (alpha = 0) thì khoảng chưa gặp trong một lớp có xác suất 0.

    Số 0 này do mô hình, không do số học: điểm log đúng là -inf ở mọi độ chính xác.
    """
    dong = []
    for kieu, ma in (("equal_width", "M5_10"), ("equal_frequency", "M6_10")):
        mot, hai, o = 0, 0, 0
        for hoc, kd in cac_fold:
            t = QuyTrinhPhanLoai(kieu, 10).fit(X.iloc[hoc], y.iloc[hoc])
            khong = tra_bang([d == 0 for d in t.mo_hinh.dem_], t.roi_rac.transform(X.iloc[kd]).to_numpy()).any(axis=1)
            mot, hai = mot + khong.any(axis=1).sum(), hai + khong.all(axis=1).sum()
            o += sum(int((d == 0).sum()) for d in t.mo_hinh.dem_)
        dong.append({"mo_hinh": f"{ma}_alpha_0", "so_bai": len(X), "so_o_tan_suat_0_ca_5_fold": o,
                     "bai_co_it_nhat_mot_lop_xac_suat_0": int(mot), "bai_ca_hai_lop_xac_suat_0": int(hai)})
    return pd.DataFrame(dong)


# ---------- N2: dữ liệu tổng hợp ----------
def ky_vong(d, kieu, lop_dung=True):
    """Xác suất lý thuyết để tích của lớp đúng (hoặc lớp sai) bị làm tròn về 0.

    log tích = log(1/2) - (d/2) log(2 pi) - Q/2, với Q ~ khi-bình-phương d bậc tự do ở lớp đúng, và
    phi trung tâm với độ lệch KHOANG_CACH^2 ở lớp sai. Tích về 0 khi Q vượt mức dưới đây.
    """
    muc = 2 * (np.log(0.5) - d / 2 * np.log(2 * np.pi) - log_nho_nhat(kieu))
    return chi2.sf(muc, d) if lop_dung else ncx2.sf(np.maximum(muc, 0), d, KHOANG_CACH ** 2)


def mau_tong_hop(d, n, g):
    """(X, y, mu, v): d đặc trưng độc lập N(0, 1) ở lớp 0 và N(KHOANG_CACH / căn d, 1) ở lớp 1.

    Khoảng cách giữa hai tâm không đổi theo d nên độ khó phân lớp không đổi (tối ưu đúng 84,1%);
    khác biệt giữa các d chỉ còn do số học.
    """
    y = g.integers(0, 2, n)
    mu = np.array([np.zeros(d), np.full(d, KHOANG_CACH / np.sqrt(d))])
    return g.normal(size=(n, d)) + mu[y], y, mu, np.ones((2, d))


def n2(cac_d=D_KE_HOACH + D_THEM, so_lan_lap=SO_LAN_LAP, so_mau=SO_MAU_LAP, so_mpmath=SO_MAU_MPMATH_N2):
    """Mỗi d: so_lan_lap bộ dữ liệu, mỗi bộ so_mau bài; một phần của bộ đầu được so với mpmath."""
    pi, uf, sai = np.array([0.5, 0.5]), [], []
    for d in sorted(cac_d):
        g = np.random.default_rng([SEED, d])
        gom = {k: [] for k in KIEU_SO}
        for lan in range(so_lan_lap):
            X, y, mu, v = mau_tong_hop(d, so_mau, g)
            f, log_f = thua_so_chuan(X, mu, v)
            ket = {k: hai_cach(pi, f, log_f, k) for k in KIEU_SO}
            lp64 = ket[np.float64][1]
            for k, (q, lp) in ket.items():
                gom[k].append(dem_underflow(q) | {
                    "ty_le_lop_dung_bang_0": (q[np.arange(so_mau), y] == 0).mean(),
                    "ty_le_lop_sai_bang_0": (q[np.arange(so_mau), 1 - y] == 0).mean(),
                    "nhan_khac_lse_float64": np.mean((q[:, 1] >= q[:, 0]) != (lp64[:, 1] >= lp64[:, 0])),
                    "do_dung_tich": np.mean((q[:, 1] >= q[:, 0]) == y),
                    "do_dung_lse": np.mean((lp[:, 1] >= lp[:, 0]) == y)})
            if lan == 0 and d in D_KE_HOACH:
                h = slice(0, so_mpmath)
                with mpmath.workdps(CHU_SO_MPMATH):
                    lpi = [mpmath.log(mpmath.mpf(1) / 2)] * 2
                dung = log_softmax_mpmath(diem_mpmath(lpi, log_chuan_mpmath(X[h], mu, v)))
                for k, (q, lp) in ket.items():
                    for cach, r in so_voi_tham_chieu(q[h], lp[h], *dung).items():
                        sai.append({"d": d, "kieu_so": k.__name__, "cach": cach} | r)
        for k, dong in gom.items():
            b = pd.DataFrame(dong)
            uf.append({"d": d, "theo_ke_hoach": int(d in D_KE_HOACH), "kieu_so": k.__name__,
                       "so_bai": so_lan_lap * so_mau} | b.mean().to_dict() |
                      {"do_lech_chuan_giua_cac_lan_lop_dung": b["ty_le_lop_dung_bang_0"].std(),
                       "ky_vong_lop_dung": float(ky_vong(d, k)), "ky_vong_lop_sai": float(ky_vong(d, k, False))})
    uf = pd.DataFrame(uf).rename(columns={"so_bai_nan_sau_chuan_hoa": "so_bai_nan_moi_lan",
                                          "so_bai_inf": "so_bai_inf_moi_lan"})
    return {"n2_underflow": uf, "n2_sai_so_mpmath": pd.DataFrame(sai)}


# ---------- Hình ----------
def ve_diem_log(diem):
    """Phân bố điểm log (lớp nhỏ hơn) của bốn mô hình, so với mức về 0 của float32 và float64."""
    hinh, truc = plt.subplots(len(diem), 1, figsize=(7.5, 6.2), layout="constrained", sharex=True)
    bien = np.arange(-900, 1, 10)
    for ax, (ma, s) in zip(truc, diem.items()):
        nho = s.min(axis=1)
        ngoai = int((nho < bien[0]).sum())
        ax.hist(nho, bien, color=MAU[1], edgecolor="white", linewidth=0.3)
        for k, net in ((np.float32, "--"), (np.float64, "-")):
            ax.axvline(log_nho_nhat(k), color=CHU, linestyle=net, linewidth=1.3,
                       label=f"Mức về 0 của {k.__name__}: {so_vn(log_nho_nhat(k), 1)}")
        ax.set_ylabel(f"{ma}\nSố bài")
        ax.yaxis.set_major_formatter(lambda v, _: so_vn(v))
        ax.grid(axis="y")
        if ngoai:
            ax.text(0.22, 0.6, f"{ngoai} bài có giá trị dưới −900, ngoài hình", transform=ax.transAxes, fontsize=8)
    truc[-1].set_xlabel("log của P(c) nhân tích các P(x$_i$|c), lấy lớp có giá trị nhỏ hơn")
    hinh.legend(*truc[0].get_legend_handles_labels(), loc="outside upper center", ncols=2, frameon=False)
    return hinh


def ve_n2(b):
    """Tỷ lệ tích của lớp đúng bằng 0 theo d: đường là lý thuyết, điểm là thực nghiệm."""
    hinh, ax = plt.subplots(figsize=(7.5, 4), layout="constrained")
    d = np.unique(np.geomspace(30, 6000, 600).astype(int))
    for k, mau, net, dau in ((np.float32, MAU[0], "--", "s"), (np.float64, MAU[1], "-", "o")):
        # d thêm chỉ vẽ ở vùng chuyển tiếp của chính kiểu số đó, để các điểm không chồng nhau
        gan = b["d"].between(40, 90) if k is np.float32 else b["d"].between(450, 600)
        c = b[(b["kieu_so"] == k.__name__) & (gan | (b["theo_ke_hoach"] == 1))]
        ax.plot(d, 100 * ky_vong(d, k), net, color=mau, linewidth=1.6, label=f"{k.__name__}, lý thuyết")
        ax.plot(c["d"], 100 * c["ty_le_lop_dung_bang_0"], dau, color=mau, markerfacecolor="white",
                markeredgewidth=1.5, markersize=6, label=f"{k.__name__}, thực nghiệm")
    ax.set_xscale("log")
    ax.set_xticks(D_KE_HOACH, [so_vn(v) for v in D_KE_HOACH])
    ax.minorticks_off()
    ax.set(xlabel="Số đặc trưng d (thang log)", ylabel="Tỷ lệ bài có tích của lớp đúng bằng 0 (%)")
    ax.grid(axis="y")
    hinh.legend(loc="outside upper center", ncols=4, frameon=False)
    return hinh


def sai_so_dang_mu(b):
    """Sai số cách nhau nhiều bậc nên ghi 2 chữ số có nghĩa thay vì làm tròn 6 chữ số thập phân."""
    return b.assign(**{c: b[c].map(lambda v: "" if np.isnan(v) else f"{v:.1e}") for c in b if c.startswith("sai_so")})


def main():
    X, y, cac_fold = doc_train_cv("Ổn định số: N1, N2")
    THU_MUC_KET_QUA.mkdir(parents=True, exist_ok=True)
    bang, diem = n1(X, y, cac_fold)
    bang |= {"n1_alpha_0": alpha_bang_0(X, y, cac_fold)} | n2()
    for ten, b in bang.items():
        b = sai_so_dang_mu(b).round(6)
        ghi_csv(b, THU_MUC_KET_QUA / f"{ten}.csv")
        print(f"--- {ten}\n{b.to_string(index=False)}")
    for ten, hinh in (("n1_diem_log", ve_diem_log(diem)), ("n2_underflow", ve_n2(bang["n2_underflow"]))):
        hinh.savefig(THU_MUC_KET_QUA / f"{ten}.png", dpi=170, facecolor="white")
        plt.close(hinh)


if __name__ == "__main__":
    main()
