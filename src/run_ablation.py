"""Phân tích bổ trợ: lựa chọn đặc trưng M8 và mRMR, bộ đặc trưng A1, loại 12 biến nghi ngờ A2 (đề cương 4.5, 5.2).

M8 chính: nhánh của M7 (equal-frequency 3 khoảng) với alpha GIỮ NGUYÊN của M7, để chỉ khác nhau ở số biến.
M8_tu: alpha tối ưu lại cho từng k. M8_10a1: 10 khoảng, alpha = 1, để khớp số thăm dò. Hai bản đầu có alpha
chọn trên chính 5 fold dùng để chấm nên lạc quan như M7. Không kết quả nào ở đây đổi danh sách ứng viên
của mô hình cuối.

Chạy: docker compose run --rm lab python src/run_ablation.py   (sau run_optimization.py)
Sinh: results/bo_tro/ (chỉ dùng train)
"""

from functools import partial

import numpy as np
import pandas as pd

from calibration import MoHinhHieuChinh
from categorical_nb import QuyTrinhPhanLoai
from data import GOC_REPO, ghi_csv
from eda import MAU, plt, so_vn
from evaluation import QuyTrinh, chay_cv, chon_cau_hinh, doc_train_cv, gop, hieu_theo_fold
from feature_selection import QuyTrinhChonBien, xep_hang
from feature_sets import BIEN_TRUNG, tao_bo
from mixed_nb import NaiveBayesHonHop
from optimization import brent_co_chan
from preprocessing import TienXuLySo
from run_gaussian import tao as tao_gaussian
from run_mixed_controls import LogisticSklearn
from run_optimization import MIEN, THU_MUC_KET_QUA as THU_MUC_O1, MucTieuAlpha, luu_hinh, tim

THU_MUC_KET_QUA = GOC_REPO / "results" / "bo_tro"
CAC_K = (10, 20, 30, 40, 58)
EF3, EF10 = ("equal_frequency", 3), ("equal_frequency", 10)
COT = ["log_loss", "macro_f1", "roc_auc", "brier", "ece"]


def alpha_m7():
    """alpha của M7: nghiệm Brent của hàm mục tiêu alpha_EF3 ở thí nghiệm O1."""
    b = pd.read_csv(THU_MUC_O1 / "o1_so_sanh.csv")
    return 10 ** b.loc[(b["ham_muc_tieu"] == "alpha_EF3") & (b["phuong_phap"] == "Brent"), "nghiem_log10"].item()


def bien_nghi_ngo(X):
    """12 biến kw_* và self_reference_*."""
    return [c for c in X if c.startswith(("kw_", "self_reference_"))]


def fs2_giu_0_1(X):
    """FS2 nhưng giữ cột 0/1 của chủ đề và ngày đăng, cho mô hình Gaussian vốn không nhận biến danh nghĩa.

    Bỏ is_weekend và ba biến trùng như FS2. Các cột 0/1 vẫn còn phụ thuộc cấu trúc với nhau.
    """
    return tao_bo(X, "FS1").drop(columns=["is_weekend", *BIEN_TRUNG])


# ---------- M8 ----------
class MucTieuAlphaChon(MucTieuAlpha):
    """J(log10 alpha) khi mỗi fold chỉ dùng các biến cot_fold[k]: biến bị loại đóng góp 0 vào điểm log."""

    def __init__(self, X, y, cac_fold, ch, cot_fold):
        super().__init__(X, y, cac_fold, *ch)
        for f, cot in zip(self.fold, cot_fold):
            f["giu"] = np.repeat(X.columns.isin(cot), f["m"].k)[:, None]

    @staticmethod
    def _log_hop_ly(f, alpha):
        f["m"].lam_tron(alpha)
        return f["B"] @ (np.concatenate([b.T for b in f["m"].log_p_]) * f["giu"])


def alpha_toi_uu_theo_k(X, y, cac_fold, k, cach="mi"):
    cot = [xep_hang(X.iloc[hoc], y.iloc[hoc], *EF3, cach)[:k] for hoc, _ in cac_fold]
    return 10 ** tim(MucTieuAlphaChon(X, y, cac_fold, EF3, cot), MIEN["alpha"], brent_co_chan)[1][0]


def chay_m8(X, y, cac_fold):
    """({mã: KetQua}, bảng mô tả). Mã M8_<cách>_<k>; hậu tố _tu là alpha tối ưu lại, _10a1 là bản đối chiếu."""
    a7, kq, dong = alpha_m7(), {}, []
    for cach in ("mi", "mrmr"):
        for k in CAC_K:
            for hau, ch, alpha in (("", EF3, a7), ("_tu", EF3, None), ("_10a1", EF10, 1.0)):
                alpha = alpha or alpha_toi_uu_theo_k(X, y, cac_fold, k, cach)
                ma = f"M8_{cach}_{k}{hau}"
                kq[ma] = chay_cv(X, y, cac_fold, lambda: QuyTrinhChonBien(k, *ch, alpha, cach))
                dong.append({"cau_hinh": ma, "cach": cach, "k": k, "phien_ban": hau or "alpha của M7",
                             "so_khoang": ch[1], "log10_alpha": np.log10(alpha)})
    return kq, pd.DataFrame(dong)


def bang_bien_duoc_chon(X, y, cac_fold):
    """Hạng của từng biến theo MI và mRMR (3 khoảng), trung bình 5 fold, và số fold nằm trong 10, 20 biến đầu."""
    ra = pd.DataFrame({"bien": X.columns})
    for cach in ("mi", "mrmr"):
        hang = pd.DataFrame([{c: i for i, c in enumerate(xep_hang(X.iloc[h], y.iloc[h], *EF3, cach), 1)}
                             for h, _ in cac_fold])[X.columns]
        ra[f"hang_tb_{cach}"] = hang.mean().to_numpy()
        for k in (10, 20):
            ra[f"so_fold_top{k}_{cach}"] = (hang <= k).sum().to_numpy()
    return ra.sort_values("hang_tb_mi", kind="stable")


# ---------- A1, A2 ----------
def mo_hinh_co_so():
    """{mã: hàm tạo}. M10_10 là mô hình được chọn ở ngày 16, chưa dùng tau."""
    a7 = alpha_m7()
    return {"M1": partial(tao_gaussian, "M1"), "M3": partial(tao_gaussian, "M3"),
            "M6": partial(QuyTrinhPhanLoai, *EF3), "M6_10": partial(QuyTrinhPhanLoai, *EF10),
            "M7": partial(QuyTrinhPhanLoai, *EF3, a7),
            "M10": lambda: MoHinhHieuChinh(partial(QuyTrinhPhanLoai, *EF3)),
            "M10_10": lambda: MoHinhHieuChinh(partial(QuyTrinhPhanLoai, *EF10)),
            "M11": NaiveBayesHonHop, "M12": lambda: QuyTrinh(TienXuLySo("log1p"), LogisticSklearn())}


def chay_a1(X, y, cac_fold):
    """M3, M6, M6_10, M10_10, M11 trên FS0, FS1, FS2; mã <mô hình>@<bộ>."""
    bo, tao = {b: tao_bo(X, b) for b in ("FS0", "FS1", "FS2")}, mo_hinh_co_so()
    return {f"{ma}@{b}": chay_cv(fs2_giu_0_1(X) if ma == "M3" and b == "FS2" else Xb, y, cac_fold, tao[ma])
            for ma in ("M3", "M6", "M6_10", "M10_10", "M11") for b, Xb in bo.items()}


def chay_a2(X, y, cac_fold):
    """Mọi mô hình trên đủ 58 biến và khi bỏ 12 biến; riêng M6_10 tách thêm từng nhóm."""
    nn = bien_nghi_ngo(X)
    kw = [c for c in nn if c.startswith("kw_")]
    ref = [c for c in nn if c not in kw]
    tao = mo_hinh_co_so()
    kq = {}
    for ma, t in tao.items():
        kq[ma] = chay_cv(X, y, cac_fold, t)
        kq[f"{ma}-12"] = chay_cv(X.drop(columns=nn), y, cac_fold, t)
    for ten, Xb in (("bỏ kw", X.drop(columns=kw)), ("bỏ self_reference", X.drop(columns=ref)), ("chỉ 12 biến", X[nn])):
        kq[f"M6_10 {ten}"] = chay_cv(Xb, y, cac_fold, tao["M6_10"])
    return kq


def bang_thu_hang(bang):
    """Trung bình 5 fold và thứ hạng Macro-F1 trước và sau khi bỏ 12 biến."""
    tb = bang.groupby("cau_hinh", sort=False)[COT].mean()
    ma = [m for m in tb.index if f"{m}-12" in tb.index]
    a, b = tb.loc[ma], tb.loc[[f"{m}-12" for m in ma]].set_axis(ma)
    ra = pd.DataFrame({"cau_hinh": ma})
    for c in COT:
        ra[c], ra[f"{c}_bo_12"] = a[c].to_numpy(), b[c].to_numpy()
    ra["hang"] = a["macro_f1"].rank(ascending=False, method="min").astype(int).to_numpy()
    ra["hang_bo_12"] = b["macro_f1"].rank(ascending=False, method="min").astype(int).to_numpy()
    return ra


# ---------- Hình ----------
def ve_m8(b):
    """Macro-F1 và Log Loss theo số biến, ba phiên bản, hai cách chọn."""
    hinh, truc = plt.subplots(1, 3, figsize=(10.5, 3.6), layout="constrained")
    ten = {"alpha của M7": "3 khoảng, alpha của M7", "_tu": "3 khoảng, alpha tối ưu theo k",
           "_10a1": "10 khoảng, alpha = 1"}
    for ax, (pb, tieu_de) in zip(truc, ten.items()):
        phai = ax.twinx()
        for cach, net in (("mi", "-"), ("mrmr", "--")):
            c = b[(b["phien_ban"] == pb) & (b["cach"] == cach)]
            nhan = {"mi": "MI", "mrmr": "mRMR"}[cach]
            ax.plot(c["k"], c["macro_f1"], net + "o", color=MAU[1], markersize=5, label=f"Macro-F1, {nhan} (trái)")
            phai.plot(c["k"], c["log_loss"], net + "s", color=MAU[0], markersize=5, markerfacecolor="white",
                      label=f"Log Loss, {nhan} (phải)")
        ax.set_title(tieu_de, fontsize=10)
        ax.set(xlabel="Số biến k", ylim=(0.58, 0.66))
        ax.set_xticks([10, 20, 30, 40, 58])
        phai.spines["right"].set_visible(True)
        ax.yaxis.set_major_formatter(lambda v, _: so_vn(v, 2))
        phai.yaxis.set_major_formatter(lambda v, _: so_vn(v, 4))
        ax.grid(axis="y")
    truc[0].set_ylabel("Macro-F1")
    phai.set_ylabel("Log Loss")
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = phai.get_legend_handles_labels()
    hinh.legend(h1 + h2, l1 + l2, loc="outside upper center", ncols=4, frameon=False)
    return hinh


def main():
    X, y, cac_fold = doc_train_cv("M8, A1, A2")
    kq8, mo_ta = chay_m8(X, y, cac_fold)
    b8 = gop(kq8)
    chon, xep = chon_cau_hinh(b8[b8["cau_hinh"].isin([f"M8_mi_{k}" for k in CAC_K])])
    kq1, kq2 = chay_a1(X, y, cac_fold), chay_a2(X, y, cac_fold)
    b1, b2 = gop(kq1), gop(kq2)
    tb = lambda b: b.groupby("cau_hinh", sort=False)[COT].mean().reset_index()  # noqa: E731
    m8 = mo_ta.merge(tb(b8), on="cau_hinh")
    cap8 = [(f"M8_{c}_58{h}", f"M8_{c}_{k}{h}") for c in ("mi", "mrmr") for h in ("", "_tu", "_10a1") for k in CAC_K[:-1]]
    cap1 = [(f"{m}@FS0", f"{m}@{b}") for m in ("M3", "M6", "M6_10", "M10_10", "M11") for b in ("FS1", "FS2")]
    cap2 = [(m, f"{m}-12") for m in mo_hinh_co_so()] + [("M6_10", m) for m in kq2 if " " in m]
    ra = {"m8_tong_hop.csv": m8, "m8_chi_so_fold.csv": b8, "m8_chon_k.csv": xep, "m8_hieu.csv": hieu_theo_fold(b8, cap8),
          "m8_bien.csv": bang_bien_duoc_chon(X, y, cac_fold), "a1_tong_hop.csv": tb(b1), "a1_chi_so_fold.csv": b1,
          "a1_hieu.csv": hieu_theo_fold(b1, cap1), "a2_tong_hop.csv": tb(b2), "a2_chi_so_fold.csv": b2,
          "a2_hieu.csv": hieu_theo_fold(b2, cap2), "a2_thu_hang.csv": bang_thu_hang(b2)}
    THU_MUC_KET_QUA.mkdir(parents=True, exist_ok=True)
    for ten, b in ra.items():
        ghi_csv(b.round(6), THU_MUC_KET_QUA / ten)
        if "fold" not in ten:
            print(f"--- {ten}\n{b.round(4).to_string(index=False)}")
    print("M8 theo quy tắc chọn:", chon)
    luu_hinh(THU_MUC_KET_QUA, {"m8_so_bien": ve_m8(m8)})


if __name__ == "__main__":
    main()
