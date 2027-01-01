"""Vẽ các hình của báo cáo cuối từ CSV trong ``results/``, đúng bề rộng dòng chữ để không bị thu nhỏ khi in A4.

Chỉ đọc số và dự đoán đã ghi, không học và không chấm lại mô hình nào. Đường ROC và precision-recall dựng từ
điểm log đã lưu trong ``results/kiem_thu/test/du_doan.csv``.

Chạy: docker compose run --rm lab python report/tong_hop/_ve_hinh.py
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

DAY = Path(__file__).resolve().parent
KQ = DAY.parents[1] / "results"
RONG = 6.3  # bề rộng dòng chữ, inch
CAM, XANH, XAM, CHU = "#f47230", "#257de0", "#8a8a8a", "#191919"
plt.rcParams.update({"font.size": 8.5, "axes.titlesize": 9, "axes.labelsize": 8.5, "legend.fontsize": 8, "xtick.labelsize": 8, "ytick.labelsize": 8, "text.color": CHU, "axes.labelcolor": CHU,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.6, "axes.axisbelow": True, "legend.frameon": False,
                     "lines.linewidth": 1.6, "figure.constrained_layout.use": True, "savefig.dpi": 200})


def phay(ax, truc="xy", n=None):
    """Nhãn trục dùng dấu phẩy thập phân."""
    f = matplotlib.ticker.FuncFormatter(lambda v, _: (f"{v:g}" if n is None else f"{v:.{n}f}").replace(".", ",").replace("-", "−"))
    for t in truc:
        (ax.xaxis if t == "x" else ax.yaxis).set_major_formatter(f)


def luu(fig, ten):
    fig.savefig(DAY / "hinh" / ten)
    plt.close(fig)


def popular_theo_nhom():
    fig, ax = plt.subplots(1, 2, figsize=(RONG, 2.7), sharex=True)
    tb = pd.read_csv(KQ / "chia_du_lieu/thong_ke.csv", index_col="chi_tieu").loc["ty_le_popular_train", "gia_tri"] * 100
    for a, f, t in ((ax[0], "chu_de", "Theo chủ đề"), (ax[1], "ngay", "Theo ngày đăng")):
        b = pd.read_csv(KQ / f"eda/popular_theo_{f}.csv")
        b = b.sort_values("ty_le_popular", ascending=False)[::-1] if f == "chu_de" else b[::-1]
        p = 100 * b["ty_le_popular"]
        a.errorbar(p, b["nhom"], xerr=[p - 100 * b["ktc95_duoi"], 100 * b["ktc95_tren"] - p], fmt="o", ms=5, color=XANH, elinewidth=1.4)
        a.axvline(tb, color=XAM, lw=1, ls="--")
        a.set(title=t, xlabel="Tỷ lệ Popular (%)", xlim=(30, 82))
        a.grid(axis="y", visible=False)
    luu(fig, "popular_theo_nhom.png")


def khao_sat_toi_uu():
    b = pd.read_csv(KQ / "toi_uu/o1_khao_sat.csv")
    o1 = pd.read_csv(KQ / "hieu_chinh/o1_day_du.csv").query("phuong_phap == 'Brent'").set_index("ham_muc_tieu")
    fig, ax = plt.subplots(2, 2, figsize=(RONG, 4.3))
    for a, (h, t, x) in zip(ax.flat, (("alpha_EF3", "α, chia theo tần suất, 3 khoảng", "log$_{10}$ α"), ("alpha_EF10", "α, chia theo tần suất, 10 khoảng", "log$_{10}$ α"),
                                      ("alpha_EW10", "α, chia đều độ rộng, 10 khoảng", "log$_{10}$ α"), ("var_smoothing_YJ", "s, Gaussian NB sau Yeo-Johnson", "log$_{10}$ s"))):
        d = b[b["ham_muc_tieu"] == h].sort_values("log10_tham_so")
        a.plot(d["log10_tham_so"], d["log_loss"], "-o", ms=2.6, color=XANH)
        r = o1.loc[h]
        a.plot(r["nghiem_log10"], r["log_loss"], "*", ms=11, color=CAM, zorder=5, label="nghiệm được nhận")
        if pd.notna(r["nghiem_suy_bien"]):
            a.plot(r["nghiem_suy_bien"], r["log_loss_suy_bien"], "X", ms=7, color=CHU, zorder=5, label="nghiệm suy biến, bị loại")
        a.set(title=t, xlabel=x, ylabel="Log Loss")
        if h == "alpha_EW10":
            a.set_ylim(top=1.06)  # chừa chỗ cho chú giải
        a.legend(loc="upper left" if h == "alpha_EW10" else "best")
        phay(a)
    luu(fig, "khao_sat_toi_uu.png")


def reliability():
    b = pd.read_csv(KQ / "phan_tich/reliability.csv")
    fig, ax = plt.subplots(1, 4, figsize=(RONG, 2.15), sharey=True)
    for a, m, t, c in zip(ax, ("M3", "M6_10", "M9", "M12"), ("Gaussian NB,\nYeo-Johnson", "Mô hình cuối,\ntrước hiệu chỉnh", "Mô hình cuối,\nsau hiệu chỉnh", "Logistic\nRegression"), (CAM, CAM, XANH, XAM)):
        d = b[(b["cau_hinh"] == m) & (b["so_bai"] > 0)]
        y = d["ty_le_popular"]
        a.plot([0, 1], [0, 1], "--", color=XAM, lw=1)
        a.errorbar(d["p_trung_binh"], y, yerr=[y - d["ktc95_duoi"], d["ktc95_tren"] - y], fmt="-o", ms=3, lw=1.2, elinewidth=0.9, color=c)
        a.set(title=t, xlim=(0, 1), ylim=(0, 1), xticks=(0, 0.5, 1), aspect="equal")
        phay(a)
    ax[0].set_ylabel("Tỷ lệ Popular thật")
    fig.supxlabel("Xác suất Popular do mô hình đưa ra", fontsize=8.5)
    luu(fig, "reliability.png")


def nham_lan():
    b = pd.read_csv(KQ / "kiem_thu/test/chi_so.csv", index_col="mo_hinh")
    fig, ax = plt.subplots(1, 3, figsize=(RONG, 2.25), sharey=True)
    for a, m, t in zip(ax, ("M3", "M9", "M13"), ("Gaussian NB, Yeo-Johnson", "Mô hình cuối", "Random Forest")):
        r = b.loc[m]
        x = np.array([[r["tn"], r["fp"]], [r["fn"], r["tp"]]])
        p = x / x.sum(1, keepdims=True)
        a.imshow(p, cmap="Blues", vmin=0, vmax=1.7)
        for i in range(2):
            for j in range(2):
                a.text(j, i, f"{int(x[i, j]):,}".replace(",", ".") + f"\n({100 * p[i, j]:.1f}%)".replace(".", ","), ha="center", va="center", fontsize=8.5)
        a.set(title=t, xticks=(0, 1), yticks=(0, 1), xticklabels=("Unpopular", "Popular"), yticklabels=("Unpopular", "Popular"), xlabel="Nhãn đoán")
        a.grid(False)
    ax[0].set_ylabel("Nhãn thật")
    luu(fig, "nham_lan.png")


def roc_pr():
    b = pd.read_csv(KQ / "kiem_thu/test/du_doan.csv")
    y = b["y"].to_numpy()
    fig, ax = plt.subplots(1, 2, figsize=(RONG, 2.9))
    for m, t, c, k in (("M1", "M1: Gaussian, dữ liệu gốc", CAM, ":"), ("M3", "M3: Gaussian, Yeo-Johnson", CAM, "-"), ("M9", "M9: mô hình cuối", XANH, "-"), ("M12", "M12: Logistic Regression", XAM, "-"), ("M13", "M13: Random Forest", CHU, "-")):
        z = b[f"z_{m}"].to_numpy()
        i = np.argsort(-z, kind="stable")
        cuoi = np.r_[np.flatnonzero(np.diff(z[i])), len(z) - 1]  # gộp các bài bằng điểm
        tp = np.cumsum(y[i])[cuoi]
        fp = cuoi + 1 - tp
        ax[0].plot(np.r_[0, fp / (1 - y).sum()], np.r_[0, tp / y.sum()], k, color=c, lw=1.3, label=t)
        cat = cuoi >= 50  # bỏ đoạn đầu chỉ có vài bài, dao động mạnh
        ax[1].plot(tp[cat] / y.sum(), (tp / (tp + fp))[cat], k, color=c, lw=1.3)
    ax[0].plot([0, 1], [0, 1], "--", color=XAM, lw=0.9)
    ax[1].axhline(y.mean(), color=XAM, lw=0.9, ls="--")
    ax[0].set(title="ROC", xlabel="Tỷ lệ Unpopular bị đoán nhầm", ylabel="Tỷ lệ Popular tìm được")
    ax[1].set(title="Precision–recall", xlabel="Recall của lớp Popular", ylabel="Precision của lớp Popular", ylim=(0.5, 1))
    ax[0].legend(loc="lower right", fontsize=7)
    for a in ax:
        phay(a)
    luu(fig, "roc_pr.png")


def chu_de():
    b = pd.read_csv(KQ / "phan_tich/loi_theo_nhom.csv").query("mo_hinh == 'M9' and nhom == 'chu_de'").sort_values("ty_le_popular")
    fig, a = plt.subplots(figsize=(RONG, 1.95))
    that, doan = 100 * b["ty_le_popular"], 100 * b["ty_le_doan_popular"]
    a.hlines(b["gia_tri"], that, doan, color="#c9c9c9", lw=2.2, zorder=1)
    a.scatter(that, b["gia_tri"], color=CHU, s=34, zorder=3, label="Popular thật")
    a.scatter(doan, b["gia_tri"], color=XANH, s=34, marker="D", zorder=3, label="Mô hình cuối đoán Popular")
    a.set(xlabel="Tỷ lệ số bài trong chủ đề (%)", xlim=(0, 100))
    a.grid(axis="y", visible=False)
    a.legend(loc="lower right")
    luu(fig, "chu_de.png")


def hai_chi_so():
    """Mỗi mô hình là một điểm: Log Loss và Macro-F1 trên tập kiểm tra."""
    b = pd.read_csv(KQ / "kiem_thu/test/chi_so.csv", index_col="mo_hinh")
    fig, a = plt.subplots(figsize=(RONG, 3.1))
    lech = {"M3": (6, -3), "M6": (6, -3), "M7": (6, -4), "M10": (6, -9), "M6_10": (6, 2), "M9": (-7, -12), "M12": (4, 4), "M13": (-10, 7), "M4": (6, -3), "M11": (6, -3)}
    ten = {"M6": "M6, 3 khoảng", "M6_10": "M6, 10 khoảng = M9 trước hiệu chỉnh", "M7": "M7", "M12": "Logistic Regression", "M13": "Random Forest", "M9": "M9"}
    for m in lech:
        r = b.loc[m]
        a.scatter(r["log_loss"], r["macro_f1"], s=46, color=XANH if m == "M9" else XAM if m in ("M12", "M13") else CAM, zorder=3)
        a.annotate(ten.get(m, m), (r["log_loss"], r["macro_f1"]), xytext=lech[m], textcoords="offset points", fontsize=8)
    a.annotate("", (b.loc["M9", "log_loss"] + .008, b.loc["M9", "macro_f1"]), (b.loc["M6_10", "log_loss"] - .008, b.loc["M6_10", "macro_f1"]), arrowprops={"arrowstyle": "->", "color": XANH, "lw": 1.2})
    a.set(xlabel="Log Loss (thấp hơn là tốt hơn), thang log", ylabel="Macro-F1 (cao hơn là tốt hơn)", xscale="log", ylim=(0.592, 0.664))
    a.set_xticks([0.6, 0.7, 0.8, 1, 1.5, 2])
    a.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    a.set_xlim(0.59, max(2.1, b.loc[list(lech), "log_loss"].max() * 1.15))
    phay(a)
    luu(fig, "hai_chi_so.png")


if __name__ == "__main__":
    (DAY / "hinh").mkdir(exist_ok=True)
    for f in (popular_theo_nhom, khao_sat_toi_uu, reliability, nham_lan, roc_pr, chu_de, hai_chi_so):
        f()
    print("đã vẽ 7 hình")
