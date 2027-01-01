"""Nested CV của quy trình chọn mô hình + hiệu chỉnh + ngưỡng, và mô hình cuối M9 (đề cương 5.1).

Quy trình QT (hàm hoc_quy_trinh), chỉ nhìn phần học và các fold được đưa vào:
1. Mười ứng viên cho dự đoán ngoài fold. Macro-F1 chấm ở ngưỡng 0,5.
2. Log Loss sau hiệu chỉnh của mỗi fold dùng T ước lượng từ các fold CÒN LẠI, nên không chấm T trên
   chính dự đoán đã dùng để fit nó.
3. Chọn ứng viên bằng evaluation.chon_cau_hinh.
4. T và tau của ứng viên được chọn học trên toàn bộ dự đoán ngoài fold.

Nested CV: 5 fold ngoài đã khóa; trong mỗi phần học, QT chạy trên 3 fold trong (phân tầng, seed 42). Fold
ngoài chỉ để chấm. Mô hình cuối: chạy đúng QT đó trên 5 fold của toàn train.

Chạy: docker compose run --rm lab python src/run_nested_cv.py
Sinh: results/nested/ (chỉ dùng train)
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

from calibration import Temperature, log_p_tu_log_odds, mat_mat
from categorical_nb import QuyTrinhPhanLoai
from data import GOC_REPO, ghi_csv
from eda import CHU, MAU, plt, so_vn
from evaluation import CHU_SO_LOG_ODDS, CHU_SO_P, chay_cv, chon_cau_hinh, doc_train_cv, lam_tron_nghia
from mixed_nb import NaiveBayesHonHop
from run_categorical import CAU_HINH
from run_gaussian import tao as tao_gaussian
from run_optimization import luu_hinh
from split import SEED
from threshold import chi_so_nguong, quet_nguong, tim_nguong

THU_MUC_KET_QUA = GOC_REPO / "results" / "nested"
SO_FOLD_TRONG = 3
# Danh sách khóa trước ở đề cương 5.1: M3, M5 và M6 với 3/5/7/10 khoảng, M11; tham số làm trơn mặc định
UNG_VIEN = {"M3": lambda: tao_gaussian("M3"),
            **{ma: lambda ch=ch: QuyTrinhPhanLoai(*ch) for ma, ch in CAU_HINH.items()},
            "M11": NaiveBayesHonHop}
COT_CHI_SO = ["macro_f1", "f1_popular", "accuracy", "log_loss", "roc_auc", "brier", "ece"]


@dataclass
class KetQuaChon:
    """Kết quả của QT: ma, T, tau dùng để dự đoán; bang là chỉ số từng fold của mọi ứng viên."""

    ma: str
    T: float
    tau: float
    macro_f1_tai_tau: float  # chấm trên chính dự đoán dùng để chọn tau: lạc quan
    bang: pd.DataFrame
    xep_hang: pd.DataFrame
    z: dict


def cac_fold_trong(X, y):
    return list(StratifiedKFold(SO_FOLD_TRONG, shuffle=True, random_state=SEED).split(X, y))


def log_loss_cheo(z, y, cac_fold):
    """[(T, Log Loss)] của từng fold; T fit trên dự đoán ngoài fold của các fold còn lại."""
    ra = []
    for _, kd in cac_fold:
        khac = np.ones(len(z), dtype=bool)
        khac[kd] = False
        T = Temperature().fit(z[khac], y[khac]).T_
        ra.append((T, mat_mat(z[kd] / T, y[kd])))
    return ra


def cham_ung_vien(X, y, cac_fold, ung_vien=None):
    """(bảng chỉ số từng fold, {mã: log-odds ngoài fold}). Cột log_loss là giá trị SAU hiệu chỉnh."""
    dong, z = [], {}
    for ma, tao in (ung_vien or UNG_VIEN).items():
        kq = chay_cv(X, y, cac_fold, tao)
        z[ma] = kq.du_doan["log_odds"].to_numpy()
        for (_, c), (T, ll) in zip(kq.chi_so.iterrows(), log_loss_cheo(z[ma], y.to_numpy(), cac_fold)):
            dong.append({"cau_hinh": ma, "fold": int(c["fold"]), "macro_f1": c["macro_f1"], "log_loss": ll,
                         "log_loss_truoc_hieu_chinh": c["log_loss"], "roc_auc": c["roc_auc"], "T": T})
    return pd.DataFrame(dong), z


def hieu_chinh_va_nguong(z, y):
    """(T, KetQuaNguong) học trên cùng tập dự đoán ngoài fold; tau áp dụng cho xác suất đã hiệu chỉnh."""
    T = Temperature().fit(z, y).T_
    return T, tim_nguong(np.exp(log_p_tu_log_odds(z / T)[:, 1]), y)


def hoc_quy_trinh(X, y, cac_fold, ung_vien=None):
    """Chạy trọn QT trên phần học X, y."""
    bang, z = cham_ung_vien(X, y, cac_fold, ung_vien)
    ma, xep_hang = chon_cau_hinh(bang)
    T, n = hieu_chinh_va_nguong(z[ma], y.to_numpy())
    return KetQuaChon(ma, T, n.tau, n.macro_f1, bang, xep_hang, z)


# ---------- Bảng ----------
def bang_nested(y, cac_fold, trong, z_ngoai):
    """Mỗi fold ngoài: cấu hình, T, tau chọn ở vòng trong; chỉ số trên fold ngoài ở 0,5 và ở tau."""
    dong, y = [], y.to_numpy()
    for k, ((_, kd), q) in enumerate(zip(cac_fold, trong), 1):
        lp = log_p_tu_log_odds(z_ngoai[q.ma][kd] / q.T)
        a, b = chi_so_nguong(y[kd], lp, 0.5), chi_so_nguong(y[kd], lp, q.tau)
        dong.append({"fold": k, "cau_hinh": q.ma, "T": q.T, "tau": q.tau,
                     "macro_f1_trong_tai_tau": q.macro_f1_tai_tau,
                     "macro_f1_ngoai_tai_0.5": a["macro_f1"], "macro_f1_ngoai_tai_tau": b["macro_f1"],
                     "f1_popular_tai_0.5": a["f1_popular"], "f1_popular_tai_tau": b["f1_popular"]} |
                    {c: a[c] for c in ("log_loss", "roc_auc", "brier", "ece")})
    return pd.DataFrame(dong)


def du_doan_nested(X, y, cac_fold, trong, z_ngoai):
    """Dự đoán ngoài fold của QT: log-odds đã hiệu chỉnh, tau của fold và nhãn theo tau."""
    d = pd.DataFrame({"dong_csv": X.index, "fold": 0, "y": y.to_numpy(), "log_odds": 0.0, "tau": 0.0})
    for k, ((_, kd), q) in enumerate(zip(cac_fold, trong), 1):
        d.loc[kd, "fold"], d.loc[kd, "tau"], d.loc[kd, "log_odds"] = k, q.tau, z_ngoai[q.ma][kd] / q.T
    p = np.exp(log_p_tu_log_odds(d["log_odds"])[:, 1])
    d.insert(3, "p_popular", p)
    return d.assign(nhan=(p >= d["tau"]).astype(int))


def bang_nguong(y, cac_fold, trong, z_ngoai):
    """Lợi ích của tau với TỪNG ứng viên: lạc quan (chọn và chấm cùng chỗ) so với lồng.

    Cột lac_quan_*: tau chọn trên toàn bộ dự đoán ngoài fold của train rồi chấm ngay trên đó. Cột
    long_*: tau và T của mỗi fold ngoài học ở vòng trong. Mọi cột đều là trung bình 5 fold ngoài.
    """
    dong, y = [], y.to_numpy()
    for ma, z in z_ngoai.items():
        T, n = hieu_chinh_va_nguong(z, y)
        o = []
        for (hoc, kd), q in zip(cac_fold, trong):
            Tk, nk = hieu_chinh_va_nguong(q.z[ma], y[hoc])
            cham = lambda T, tau: chi_so_nguong(y[kd], log_p_tu_log_odds(z[kd] / T), tau)["macro_f1"]  # noqa: E731
            o.append((cham(T, 0.5), cham(T, n.tau), cham(Tk, nk.tau), nk.tau))
        o = np.array(o)
        dong.append({"cau_hinh": ma, "tau_toan_train": n.tau, "macro_f1_tai_0.5": o[:, 0].mean(),
                     "lac_quan_tai_tau": o[:, 1].mean(), "lac_quan_tang": (o[:, 1] - o[:, 0]).mean(),
                     "long_tai_tau": o[:, 2].mean(), "long_tang": (o[:, 2] - o[:, 0]).mean(),
                     "do_lech_chuan_long_tang": (o[:, 2] - o[:, 0]).std(ddof=1),
                     "so_fold_long_tang": int((o[:, 2] > o[:, 0]).sum()),
                     "tau_long_nho_nhat": o[:, 3].min(), "tau_long_lon_nhat": o[:, 3].max()})
    return pd.DataFrame(dong)


def bang_doi_chieu(y, z_ngoai):
    """Khớp số thăm dò: tau trên xác suất GỐC, chọn và chấm trên cùng dự đoán gộp 5 fold."""
    dong = []
    for ma in ("M3", "M6_3", "M6_10"):
        lp = log_p_tu_log_odds(z_ngoai[ma])
        n = tim_nguong(np.exp(lp[:, 1]), y)
        dong.append({"cau_hinh": ma, "tau": n.tau, "macro_f1_tai_0.5": chi_so_nguong(y, lp, 0.5)["macro_f1"],
                     "macro_f1_tai_tau": n.macro_f1})
    return pd.DataFrame(dong)


def bang_lac_quan(y, cac_fold, cuoi, nested):
    """Ba ước lượng Macro-F1 và Log Loss của cùng quy trình.

    lạc quan: cấu hình, T và tau chọn trên 5 fold của train rồi chấm trên chính 5 fold đó.
    chỉ cố định cấu hình: tương tự nhưng ở ngưỡng 0,5, nên chỉ còn phần lạc quan do chọn cấu hình.
    nested: mọi lựa chọn ở vòng trong.
    """
    y, z = y.to_numpy(), cuoi.z[cuoi.ma]
    chi = lambda tau: pd.DataFrame([chi_so_nguong(y[kd], log_p_tu_log_odds(z[kd] / cuoi.T), tau)  # noqa: E731
                                    for _, kd in cac_fold])
    dong = [("Chọn và chấm trên cùng 5 fold, tại tau", chi(cuoi.tau)[["macro_f1", "log_loss"]]),
            ("Chọn và chấm trên cùng 5 fold, tại 0,5", chi(0.5)[["macro_f1", "log_loss"]]),
            ("Nested CV, tại tau", nested[["macro_f1_ngoai_tai_tau", "log_loss"]]),
            ("Nested CV, tại 0,5", nested[["macro_f1_ngoai_tai_0.5", "log_loss"]])]
    return pd.DataFrame([{"uoc_luong": ten, "macro_f1": b.iloc[:, 0].mean(), "do_lech_chuan": b.iloc[:, 0].std(),
                          "log_loss": b["log_loss"].mean()} for ten, b in dong])


# ---------- Hình ----------
def ve(y, z_ngoai, cuoi, nguong):
    """Trái: Macro-F1 theo tau trên dự đoán gộp. Phải: mức tăng nhờ tau, lạc quan so với lồng."""
    hinh, (a, b) = plt.subplots(1, 2, figsize=(9.5, 3.8), layout="constrained")
    cuoi_ma = cuoi.ma
    for ma, mau, net in (("M3", MAU[0], "--"), (cuoi_ma, MAU[1], "-")):
        T, n = hieu_chinh_va_nguong(z_ngoai[ma], y)
        tau, m = quet_nguong(np.exp(log_p_tu_log_odds(z_ngoai[ma] / T)[:, 1]), y)
        a.plot(tau, m, net, color=mau, linewidth=1.5, label=f"{ma} + Temperature")
        a.plot(n.tau, n.macro_f1, "*", color=mau, markersize=13, markeredgecolor=CHU)
    a.axvline(0.5, color=CHU, linewidth=1, linestyle=":", label="Ngưỡng 0,5")
    a.set(xlim=(0.2, 0.8), ylim=(0.33, 0.67), xlabel="Ngưỡng tau (xác suất đã hiệu chỉnh)", ylabel="Macro-F1, gộp 5 fold")
    a.legend(frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1), ncols=3)
    a.grid()
    vt = np.arange(len(nguong))
    for cot, mau, dau, ten, day in (("lac_quan_tang", MAU[0], "s", "Chọn và chấm cùng chỗ", 0.13),
                                    ("long_tang", MAU[1], "o", "Tau chọn ở vòng trong", -0.13)):
        b.plot(nguong[cot], vt + day, dau, color=mau, label=ten)
    b.axvline(0, color=CHU, linewidth=1)
    b.set(xlabel="Macro-F1 tại tau trừ Macro-F1 tại 0,5")
    b.set_yticks(vt, nguong["cau_hinh"])
    b.invert_yaxis()
    b.legend(frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1), ncols=2)
    b.grid(axis="x")
    for truc in (a.xaxis, a.yaxis, b.xaxis):
        truc.set_major_formatter(lambda v, _, le=3 if truc is b.xaxis else 2: so_vn(v, le))
    return hinh


def main():
    X, y, cac_fold = doc_train_cv("Nested CV và mô hình cuối")
    cuoi = hoc_quy_trinh(X, y, cac_fold)
    trong = [hoc_quy_trinh(X.iloc[h], y.iloc[h], cac_fold_trong(X.iloc[h], y.iloc[h])) for h, _ in cac_fold]
    nested, nguong = bang_nested(y, cac_fold, trong, cuoi.z), bang_nguong(y, cac_fold, trong, cuoi.z)
    vong_trong = pd.concat([q.xep_hang.assign(fold_ngoai=k) for k, q in enumerate(trong, 1)], ignore_index=True)
    ra = {"nested_fold.csv": nested, "vong_trong.csv": vong_trong, "chon_mo_hinh_cuoi.csv": cuoi.xep_hang,
          "ung_vien_fold.csv": cuoi.bang, "lac_quan.csv": bang_lac_quan(y, cac_fold, cuoi, nested),
          "nguong_theo_ung_vien.csv": nguong, "doi_chieu_nguong.csv": bang_doi_chieu(y.to_numpy(), cuoi.z),
          "mo_hinh_cuoi.csv": pd.DataFrame([{"cau_hinh": cuoi.ma, "T": cuoi.T, "tau": cuoi.tau}])}
    THU_MUC_KET_QUA.mkdir(parents=True, exist_ok=True)
    for ten, b in ra.items():
        ghi_csv(b.round(6), THU_MUC_KET_QUA / ten)
        print(f"--- {ten}\n{b.round(4).to_string(index=False)}")
    d = du_doan_nested(X, y, cac_fold, trong, cuoi.z)
    ghi_csv(d.assign(p_popular=lam_tron_nghia(d["p_popular"], CHU_SO_P), tau=d["tau"].round(6),
                     log_odds=lam_tron_nghia(d["log_odds"], CHU_SO_LOG_ODDS)), THU_MUC_KET_QUA / "du_doan_nested.csv")
    luu_hinh(THU_MUC_KET_QUA, {"nguong": ve(y.to_numpy(), cuoi.z, cuoi, nguong)})


if __name__ == "__main__":
    main()
