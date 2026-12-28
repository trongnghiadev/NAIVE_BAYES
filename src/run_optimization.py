"""So sánh Grid Search, Golden Section, Brent (mã O1); mô hình đã tối ưu M4, M7 (đề cương 4.4, 5.2).

J(t) là trung bình Log Loss của 5 fold, t = log10 của tham số. Tham số được CHỌN và CHẤM trên cùng
5 fold, nên chỉ số của M4, M7 lạc quan; đánh giá không thiên lệch nằm ở ngày 15, 16 và tập kiểm thử.

Chi phí: mọi phương pháp dùng chung lưới thưa bước 0,5 trên toàn miền rồi tinh chỉnh trong khoảng
quanh cực tiểu của lưới. Số lần gọi luôn gồm cả lưới thưa. Các phần không phụ thuộc tham số (biên
khoảng, bảng đếm, bình phương độ lệch) được tính sẵn một lần cho mọi phương pháp.

Chạy: docker compose run --rm -e SO_CONTAINER_KHAC=0 lab python src/run_optimization.py
Thêm -e BO_DO_THOI_GIAN=1 để chạy mỗi phương pháp một lần và giữ nguyên các file thời gian đã có.
Sinh: results/toi_uu/ (chỉ dùng train)
"""

import os
import platform
import time

import numpy as np
import pandas as pd
from matplotlib.ticker import MaxNLocator
from scipy.sparse import csr_matrix

from categorical_nb import CategoricalNB, QuyTrinhPhanLoai
from data import GOC_REPO, ghi_csv
from discretization import RoiRac
from eda import CHU, MAU, plt, so_vn
from evaluation import chay_cv, chi_so, doc_train_cv, gop, hieu_theo_fold, log_loss, log_tien_nghiem, luu_ket_qua
from numerical import log_softmax
from optimization import (KetQuaToiUu, SAT_BIEN, TRONG_KHOANG, XATOL, brent_co_chan, khoang_vang,
                          luoi_roi_tinh_chinh, tim_luoi)
from preprocessing import TienXuLySo
from run_gaussian import tao as tao_gaussian

THU_MUC_KET_QUA = GOC_REPO / "results" / "toi_uu"
BUOC_LUOI = 0.5
MIEN = {"alpha": (-4, 5), "var_smoothing": (-12, 3)}  # log10, đề cương 4.4
CAC_XATOL = (1e-1, 1e-2, 1e-3, 1e-4)
CAC_BUOC_LUOI = (0.5, 0.25, 0.1, 0.05, 0.02)  # lưới đều một tầng, để vẽ sai lệch theo chi phí
SO_LAN_DO = 5
DO_THOI_GIAN = os.environ.get("BO_DO_THOI_GIAN", "0") != "1"
XATOL_THAM_CHIEU = 1e-6


# ---------- Hàm mục tiêu ----------
class MucTieu:
    """J(t) = trung bình Log Loss trên các fold. Lớp con cho log_hop_ly của từng fold tại 10^t."""

    def __init__(self, y, cac_fold):
        self.fold = [{"lp": log_tien_nghiem(y.iloc[hoc]), "yk": y.iloc[kd].to_numpy()} for hoc, kd in cac_fold]
        # Log Loss của M0b trên chính các fold này: mọi bài nhận xác suất bằng tỷ lệ lớp của phần học
        self.ll_m0b = np.mean([log_loss(f["yk"], np.tile(f["lp"], (len(f["yk"]), 1))) for f in self.fold])

    def log_p(self, t):
        """log hậu nghiệm trên phần kiểm định của từng fold."""
        return [log_softmax(f["lp"] + self._log_hop_ly(f, 10.0 ** t)) for f in self.fold]

    def __call__(self, t):
        return np.mean([log_loss(f["yk"], lp) for f, lp in zip(self.fold, self.log_p(t))])

    def chi_so(self, t):
        """Trung bình 5 fold của mọi chỉ số tại t."""
        return pd.DataFrame([chi_so(f["yk"], lp) for f, lp in zip(self.fold, self.log_p(t))]).mean()


class MucTieuAlpha(MucTieu):
    """Categorical NB theo alpha. Biên khoảng và bảng đếm học một lần; mỗi t chỉ tính lại log_p_.

    Tra bảng 58 biến viết thành tích ma trận thưa B @ W: B là mã one-hot của phần kiểm định, W là
    log_p_ xếp chồng, nên một lần gọi J mất vài mili giây.
    """

    def __init__(self, X, y, cac_fold, kieu, so_khoang):
        super().__init__(y, cac_fold)
        for f, (hoc, kd) in zip(self.fold, cac_fold):
            r = RoiRac(kieu, so_khoang).fit(X.iloc[hoc])
            f["m"] = CategoricalNB(r.k_).fit(r.transform(X.iloc[hoc]), y.iloc[hoc])
            M = r.transform(X.iloc[kd]).to_numpy()
            dau = np.concatenate([[0], np.cumsum(f["m"].k)])
            f["B"] = csr_matrix((np.ones(M.size), (M + dau[:-1]).ravel(), np.arange(len(M) + 1) * M.shape[1]),
                                shape=(len(M), dau[-1]))

    @staticmethod
    def _log_hop_ly(f, alpha):
        f["m"].lam_tron(alpha)
        return f["B"] @ np.concatenate([b.T for b in f["m"].log_p_])


class MucTieuVarSmoothing(MucTieu):
    """Gaussian NB theo var_smoothing. Thống kê đủ: phương sai từng lớp và (x - mu)^2 của phần kiểm định."""

    def __init__(self, X, y, cac_fold, kieu="yeo_johnson"):
        super().__init__(y, cac_fold)
        for f, (hoc, kd) in zip(self.fold, cac_fold):
            t, yh = TienXuLySo(kieu).fit(X.iloc[hoc]), y.iloc[hoc].to_numpy()
            H, K = (t.transform(X.iloc[i]).to_numpy(dtype=np.float64) for i in (hoc, kd))
            f["ps_lon_nhat"] = H.var(axis=0).max()
            f["lop"] = [(H[yh == c].var(axis=0), (K - H[yh == c].mean(axis=0)) ** 2) for c in (0, 1)]

    @staticmethod
    def _log_hop_ly(f, s):
        ra = []
        for ps, D in f["lop"]:
            v = ps + s * f["ps_lon_nhat"]
            ra.append(-0.5 * (np.log(2 * np.pi * v).sum() + D @ (1 / v)))
        return np.column_stack(ra)


def cac_muc_tieu(X, y, cac_fold):
    """{tên: (J, tên tham số)}. EF3 là nhánh chính, EF10 là đối chứng khớp số thăm dò."""
    return {"alpha_EF3": (MucTieuAlpha(X, y, cac_fold, "equal_frequency", 3), "alpha"),
            "alpha_EF10": (MucTieuAlpha(X, y, cac_fold, "equal_frequency", 10), "alpha"),
            "alpha_EW10": (MucTieuAlpha(X, y, cac_fold, "equal_width", 10), "alpha"),
            "var_smoothing_YJ": (MucTieuVarSmoothing(X, y, cac_fold), "var_smoothing")}


# ---------- Ba phương pháp ----------
def luoi_deu(duoi, tren, buoc):
    """Lưới từ duoi đến tren; tính bằng số nguyên bước nên không cộng dồn sai số."""
    return np.round(duoi + buoc * np.arange(round((tren - duoi) / buoc) + 1), 10)


def luoi_min(ham, a, b, xatol):
    """Tầng hai của Grid Search: lưới bước xatol trong khoảng, bỏ hai đầu vì lưới thưa đã tính."""
    return tim_luoi(ham, luoi_deu(a, b, xatol)[1:-1])


def luoi_nhieu_tang(ham, a, b, xatol):
    """Grid Search nhiều tầng: bước 0,1 trong (a, b), rồi 0,01, 0,001... quanh điểm tốt nhất, tới xatol.

    Từ tầng hai chỉ tính trong một bước cũ ở mỗi phía và không tính lại điểm đã có.
    """
    vet, buoc, lo, hi = {}, 0.1, a, b
    while True:
        moi = [t for t in luoi_deu(lo, hi, buoc)[1:-1] if t not in vet]
        vet |= {t: float(ham(t)) for t in moi}
        x = min(vet, key=vet.get)
        if buoc <= xatol * (1 + 1e-9):
            break
        lo, hi, buoc = max(a, x - buoc), min(b, x + buoc), buoc / 10
    trang_thai = SAT_BIEN if min(x - a, b - x) <= 2 * xatol else TRONG_KHOANG
    return KetQuaToiUu(float(x), vet[x], trang_thai, list(vet.items()))


PHUONG_PHAP = {"Grid Search": luoi_min, "Golden Section": khoang_vang, "Brent": brent_co_chan}


def do_thoi_gian(ham, so_lan=SO_LAN_DO):
    """Trung vị thời gian của so_lan lần chạy, và kết quả của lần cuối."""
    gio = []
    for _ in range(so_lan):
        t0 = time.perf_counter()
        kq = ham()
        gio.append(time.perf_counter() - t0)
    return float(np.median(gio)), kq


def doan_mot_lop(c):
    """Mô hình đoán cùng một nhãn cho mọi bài ở cả 5 fold: không phân loại gì, dù Log Loss có thấp."""
    return c["tp"] + c["fp"] == 0 or c["tn"] + c["fn"] == 0


def la_suy_bien(c, ll_m0b):
    """Đề cương 4.4 bước 4: chỉ đoán một lớp, hoặc Log Loss không tốt hơn M0b."""
    return doan_mot_lop(c) or c["log_loss"] >= ll_m0b


def chon_nghiem(J, k):
    """(cực tiểu được nhận, cực tiểu suy biến hoặc None) của một kết quả tìm kiếm k.

    Trong các cực tiểu đã tinh chỉnh, nhận cái có Log Loss thấp nhất mà mô hình không chỉ đoán một
    lớp; cực tiểu thấp hơn nó được trả về riêng để báo cáo. Cực tiểu được nhận có thể vẫn kém M0b:
    khi đó nó chỉ là cực tiểu địa phương để báo cáo, và cột dat_yeu_cau trong bảng O1 bằng 0. Không
    cần xét M0b khi chọn, vì các cực tiểu xếp từ thấp đến cao: cái đầu đã kém M0b thì mọi cái sau
    cũng kém.
    """
    suy_bien = None
    for c in k.cuc_tieu:
        if not doan_mot_lop(J.chi_so(c[0])):
            return c, suy_bien
        suy_bien = suy_bien or c
    raise RuntimeError("Mọi cực tiểu trong miền đều chỉ đoán một lớp")


def tim(J, mien, pp, xatol=XATOL):
    """(kết quả tìm kiếm, cực tiểu được nhận, cực tiểu suy biến hoặc None)."""
    k = luoi_roi_tinh_chinh(J, luoi_deu(*mien, BUOC_LUOI), pp, xatol)
    return k, *chon_nghiem(J, k)


def dong_o1(ten, ten_pp, J, k):
    """Một dòng của bảng O1 từ kết quả tìm kiếm k."""
    (x, f, n), sb = chon_nghiem(J, k)
    c = J.chi_so(x)
    return {"ham_muc_tieu": ten, "phuong_phap": ten_pp, "nghiem_log10": x, "log_loss": f,
            "macro_f1": c["macro_f1"], "roc_auc": c["roc_auc"],
            "so_lan_goi_luoi_thua": k.so_lan_goi_luoi, "so_khoang_tinh_chinh": len(k.tinh_chinh),
            "so_lan_goi_khoang_nay": n, "tong_so_lan_goi": k.so_lan_goi, "trang_thai": k.trang_thai,
            "dat_yeu_cau": int(not la_suy_bien(c, J.ll_m0b)),
            "nghiem_suy_bien": sb and sb[0], "log_loss_suy_bien": sb and sb[1]}


def moc_nhieu_tang(ten, J, mien):
    """Mốc so sánh thứ hai cho Grid Search: cùng lưới thưa, tinh chỉnh bằng lưới nhiều tầng. Không đo thời gian."""
    return pd.DataFrame([dong_o1(ten, "Lưới nhiều tầng", J, tim(J, mien, luoi_nhieu_tang)[0])])


def so_sanh(ten, J, mien, xatol=XATOL):
    """Bảng O1 của một hàm mục tiêu: ba phương pháp cùng miền, cùng lưới thưa, cùng xatol.

    tong_so_lan_goi là chi phí của cả quy trình: lưới thưa, phần mở rộng miền và mọi khoảng được
    tinh chỉnh. so_lan_goi_khoang_nay chỉ tính khoảng chứa nghiệm.
    """
    dong, luoi = [], luoi_deu(*mien, BUOC_LUOI)
    for pp, ham in PHUONG_PHAP.items():
        giay, k = do_thoi_gian(lambda: luoi_roi_tinh_chinh(J, luoi, ham, xatol), SO_LAN_DO if DO_THOI_GIAN else 1)
        dong.append(dong_o1(ten, pp, J, k) | {"giay_trung_vi": round(giay, 4)})
    return pd.DataFrame(dong)


# ---------- Các phân tích kèm theo ----------
def log_loss_m0b():
    b = pd.read_csv(GOC_REPO / "results" / "m0" / "chi_so_fold.csv")
    return b.loc[b["cau_hinh"] == "M0b", "log_loss"].mean()


def khao_sat(ten, J, mien, mo_rong=2, buoc=BUOC_LUOI):
    """J và các chỉ số khác trên lưới thưa, thêm mo_rong đơn vị log10 về phía trên để xem hành vi ở biên."""
    dong = []
    for t in luoi_deu(mien[0], mien[1] + mo_rong, buoc):
        c = J.chi_so(t)
        dong.append({"ham_muc_tieu": ten, "log10_tham_so": t, "ngoai_mien": int(t > mien[1]),
                     "ty_le_doan_popular": (c["tp"] + c["fp"]) / c[["tp", "fp", "fn", "tn"]].sum()} |
                    c[["log_loss", "macro_f1", "roc_auc", "ece"]].to_dict())
    return pd.DataFrame(dong)


def do_nhay(ten, J, mien):
    """Sai lệch J so với tham chiếu theo số lần gọi: Golden, Brent với bốn xatol; lưới đều với năm bước.

    Tham chiếu: giá trị thấp nhất trong khoảng cực tiểu tìm được bằng Golden và Brent với xatol 10^-6.
    Lưới đều một tầng không cần lưới thưa trước. Với hàm có biên thấp hơn cực tiểu trong, lưới đều
    được chấm bằng điểm thấp nhất nằm trong khoảng cực tiểu, để so cùng một đáy.
    """
    x_tot, f_tot, _ = min((tim(J, mien, pp, XATOL_THAM_CHIEU)[1] for pp in (khoang_vang, brent_co_chan)),
                          key=lambda c: c[1])
    dong = [{"phuong_phap": ten_pp, "xatol_hoac_buoc": xatol, "x": c[0], "f": c[1], "tong_so_lan_goi": k.so_lan_goi}
            for ten_pp, pp in (("Golden Section", khoang_vang), ("Brent", brent_co_chan)) for xatol in CAC_XATOL
            for k, c, _ in [tim(J, mien, pp, xatol)]]
    for buoc in CAC_BUOC_LUOI:
        vet = tim_luoi(J, luoi_deu(*mien, buoc)).vet
        x, f = min((c for c in vet if abs(c[0] - x_tot) <= BUOC_LUOI), key=lambda c: c[1])
        dong.append({"phuong_phap": "Lưới đều", "xatol_hoac_buoc": buoc, "x": x, "f": f, "tong_so_lan_goi": len(vet)})
    b = pd.DataFrame(dong)
    b.insert(0, "ham_muc_tieu", ten)
    b["sai_lech_nghiem"] = (b["x"] - x_tot).abs()
    b["sai_lech_log_loss"] = (b["f"] - f_tot).clip(lower=0)
    return b.rename(columns={"x": "nghiem_log10", "f": "log_loss"})


def khong_luoi(ten, J, mien):
    """Golden và Brent chạy thẳng trên toàn miền, bỏ bước khảo sát lưới: rẻ hơn, nhưng có tìm đúng không?"""
    return pd.DataFrame([{"ham_muc_tieu": ten, "phuong_phap": pp, "nghiem_log10": k.x, "log_loss": k.f,
                          "so_lan_goi": k.so_lan_goi, "trang_thai": k.trang_thai}
                         for pp, ham in (("Golden Section", khoang_vang), ("Brent", brent_co_chan))
                         for k in [ham(J, *mien)]])


def cau_hinh_may():
    """Điều kiện đo thời gian. Số container khác do người chạy điền qua biến SO_CONTAINER_KHAC."""
    cpu = next((d.split(":")[1].strip() for d in open("/proc/cpuinfo", encoding="utf-8")
                if d.startswith("model name")), "không rõ")
    return pd.DataFrame([{"cpu": cpu, "so_cpu_container": os.cpu_count(), "python": platform.python_version(),
                          "numpy": np.__version__, "tai_trung_binh_1_phut": os.getloadavg()[0],
                          "so_container_khac_dang_chay": os.environ.get("SO_CONTAINER_KHAC", "không ghi"),
                          "so_lan_do": SO_LAN_DO}])


# ---------- Hình ----------
TEN_HAM = {"alpha_EF3": "alpha, equal-frequency 3 khoảng", "alpha_EF10": "alpha, equal-frequency 10 khoảng",
           "alpha_EW10": "alpha, equal-width 10 khoảng", "var_smoothing_YJ": "var_smoothing, Yeo-Johnson",
           "T_EF3": "T, equal-frequency 3 khoảng", "T_EF10": "T, equal-frequency 10 khoảng"}
KIEU_VE = {"Golden Section": (MAU[0], "s", "--"), "Brent": (MAU[1], "o", "-"), "Lưới đều": (CHU, "^", ":")}


def ve_khao_sat(ks, o1, phong_to=None):
    """J(t) và Macro-F1 trên lưới thưa; dấu sao là nghiệm của Brent; nền xám là phần ngoài miền.

    phong_to: bảng cùng dạng với ks trên miền hẹp quanh đáy, vẽ thêm một hàng ô.
    """
    nhom = list(ks.groupby("ham_muc_tieu", sort=False))
    so_o_chinh = len(nhom)
    nhom += [] if phong_to is None else list(phong_to.groupby("ham_muc_tieu", sort=False))
    hinh, truc = plt.subplots((len(nhom) + 1) // 2, 2, figsize=(9.5, 3.3 * ((len(nhom) + 1) // 2)),
                              layout="constrained", squeeze=False)
    for i, (ax, (ten, b)) in enumerate(zip(truc.flat, nhom)):
        hep = i >= so_o_chinh
        rong = b["log_loss"].max() > 10  # T rất nhỏ cho Log Loss hàng chục: dùng trục log mới thấy đáy
        ax.plot(b["log10_tham_so"], b["log_loss"], "-o", color=MAU[1], markersize=4, label="Log Loss (trục trái)")
        ax.axhline(log_loss_m0b(), color=CHU, linewidth=1, linestyle=":", label="Log Loss của M0b")
        n = o1[(o1["ham_muc_tieu"] == ten) & (o1["phuong_phap"] == "Brent")].iloc[0]
        ax.plot(n["nghiem_log10"], n["log_loss"], "*", color=CHU, markersize=13, label="Nghiệm của Brent")
        phai = ax.twinx()
        phai.plot(b["log10_tham_so"], b["macro_f1"], "--s", color=MAU[0], markersize=4, markerfacecolor="white",
                  label="Macro-F1 (trục phải)")
        phai.spines["right"].set_visible(True)
        if b["ngoai_mien"].any():
            ax.axvspan(b.loc[b["ngoai_mien"] == 1, "log10_tham_so"].min() - BUOC_LUOI, b["log10_tham_so"].max(),
                       color="#eeeeee", zorder=0)
        ax.set_title(TEN_HAM[ten] + (": phóng to quanh đáy" if hep else ""), fontsize=10)
        ax.set(xlabel="t = log10 của tham số", ylabel="Log Loss (thang log)" if rong else "Log Loss")
        phai.set_ylabel("Macro-F1")
        if rong:
            ax.set_yscale("log")
        ax.yaxis.set_major_formatter(lambda v, _, le=0 if rong else 3: so_vn(v, le))
        phai.set_ylim(0.33, 0.67)
        phai.yaxis.set_major_formatter(lambda v, _: so_vn(v, 2))
        if hep:
            ax.xaxis.set_major_formatter(lambda v, _: so_vn(v, 1))
        else:
            ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        ax.grid(axis="y")
    h1, l1 = truc[0, 0].get_legend_handles_labels()
    h2, l2 = phai.get_legend_handles_labels()
    hinh.legend(h1 + h2, l1 + l2, loc="outside upper center", ncols=4, frameon=False)
    return hinh


def ve_do_nhay(b):
    """Sai lệch Log Loss so với tham chiếu theo tổng số lần gọi hàm, hai trục log."""
    nhom = list(b.groupby("ham_muc_tieu", sort=False))
    hinh, truc = plt.subplots((len(nhom) + 1) // 2, 2, figsize=(9.5, 3.2 * ((len(nhom) + 1) // 2)),
                              layout="constrained", squeeze=False, sharey=True)
    san = 1e-10  # sai lệch nhỏ hơn mức này vẽ tại san, vì trục log không có số 0
    for ax, (ten, c) in zip(truc.flat, nhom):
        for pp, (mau, dau, net) in KIEU_VE.items():
            d = c[c["phuong_phap"] == pp].sort_values("tong_so_lan_goi")
            ax.plot(d["tong_so_lan_goi"], d["sai_lech_log_loss"].clip(lower=san), dau + net, color=mau,
                    markerfacecolor="white", markeredgewidth=1.5, markersize=6, label=pp)
        ax.set(xscale="log", yscale="log", title=TEN_HAM[ten], xlabel="Tổng số lần gọi hàm (gồm lưới thưa)",
               ylabel="Log Loss trừ tham chiếu")
        ax.set_xticks([20, 30, 50, 100, 200, 500], ["20", "30", "50", "100", "200", "500"])
        ax.minorticks_off()
        ax.grid()
    hinh.legend(*truc[0, 0].get_legend_handles_labels(), loc="outside upper center", ncols=3, frameon=False)
    return hinh


def luu_hinh(thu_muc, hinh):
    for ten, h in hinh.items():
        h.savefig(thu_muc / f"{ten}.png", dpi=170, facecolor="white")
        plt.close(h)


def main():
    X, y, cac_fold = doc_train_cv("O1, M4, M7")
    ham = cac_muc_tieu(X, y, cac_fold)
    chay = lambda f: pd.concat([f(ten, J, MIEN[ts]) for ten, (J, ts) in ham.items()], ignore_index=True)  # noqa: E731
    o1, ks, nhay = chay(so_sanh), chay(khao_sat), chay(do_nhay)
    t = o1[o1["phuong_phap"] == "Brent"].set_index("ham_muc_tieu")["nghiem_log10"]
    kq = {"M3": lambda: tao_gaussian("M3"),
          "M4": lambda: tao_gaussian("M3", 10 ** t["var_smoothing_YJ"]),
          "M6_3": lambda: QuyTrinhPhanLoai("equal_frequency", 3),
          "M7": lambda: QuyTrinhPhanLoai("equal_frequency", 3, 10 ** t["alpha_EF3"]),
          "M6_10": lambda: QuyTrinhPhanLoai("equal_frequency", 10),
          "M7_10": lambda: QuyTrinhPhanLoai("equal_frequency", 10, 10 ** t["alpha_EF10"])}
    kq = {ma: chay_cv(X, y, cac_fold, tao) for ma, tao in kq.items()}
    cap = [("M3", "M4"), ("M6_3", "M7"), ("M6_10", "M7_10"), ("M4", "M7")]
    hieu = hieu_theo_fold(gop(kq), cap)
    kq = {ma: k for ma, k in kq.items() if ma in ("M4", "M7", "M7_10")}  # M3, M6 đã lưu ở ngày 8, 9
    luu_ket_qua(THU_MUC_KET_QUA, kq, {
        "o1_so_sanh.csv": o1.drop(columns="giay_trung_vi"), "o1_khao_sat.csv": ks,
        "o1_luoi_nhieu_tang.csv": chay(moc_nhieu_tang), "o1_khong_luoi.csv": chay(khong_luoi),
        "hieu_theo_fold.csv": hieu})
    nhay["sai_lech_log_loss"] = nhay["sai_lech_log_loss"].map("{:.1e}".format)
    ghi_csv(nhay.round(6), THU_MUC_KET_QUA / "o1_do_nhay.csv")
    if DO_THOI_GIAN:
        ghi_csv(o1[["ham_muc_tieu", "phuong_phap", "tong_so_lan_goi", "giay_trung_vi"]],
                THU_MUC_KET_QUA / "o1_thoi_gian.csv")
        ghi_csv(cau_hinh_may(), THU_MUC_KET_QUA / "o1_cau_hinh_may.csv")
    print(nhay.to_string(), o1[["ham_muc_tieu", "phuong_phap", "giay_trung_vi"]].to_string(), cau_hinh_may().to_string(), sep="\n")
    nhay["sai_lech_log_loss"] = nhay["sai_lech_log_loss"].astype(float)
    luu_hinh(THU_MUC_KET_QUA, {"o1_khao_sat": ve_khao_sat(ks, o1), "o1_do_nhay": ve_do_nhay(nhay)})


if __name__ == "__main__":
    main()
