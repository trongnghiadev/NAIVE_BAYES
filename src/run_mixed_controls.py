"""Naive Bayes hỗn hợp M11 và hai đối chứng M12, M13; bảng so sánh mọi mô hình cơ sở.

M11_toi_uu: alpha và var_smoothing tối ưu luân phiên trên CHÍNH 5 fold dùng để báo cáo, nên kết
quả lạc quan, chỉ là sơ bộ.

Chạy: docker compose run --rm lab python src/run_mixed_controls.py
(sau evaluation.py, run_gaussian.py, run_categorical.py vì đọc bảng chỉ số của chúng)
Sinh: results/doi_chung/ (chỉ dùng train)
"""

from functools import cache

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression

from categorical_nb import CategoricalNB
from data import GOC_REPO
from evaluation import (QuyTrinh, bang_tu_tin, chay_cv, doc_train_cv, gop, hieu_theo_fold, log_loss,
                        log_tien_nghiem, log_tu_xac_suat, luu_ket_qua)
from mixed_nb import NaiveBayesHonHop
from naive_bayes import GaussianNB
from numerical import log_softmax
from preprocessing import TienXuLySo
from split import SEED

THU_MUC_KET_QUA = GOC_REPO / "results" / "doi_chung"
LUOI_ALPHA = np.arange(-4, 5.1, 0.5)   # log10, miền ở đề cương 4.4
LUOI_VS = np.arange(-12, 3.1, 0.5)
SO_VONG, GIAM_TOI_THIEU, XATOL = 5, 1e-4, 1e-3
SO_SANH = ["M0b", "M1", "M1b", "M2", "M3", "M5_10", "M6_3", "M6_10", "M11", "M12", "M13"]
CAP = [("M6_10", "M11"), ("M3", "M11"), ("M11", "M12"), ("M11", "M13"),
       ("M6_10", "M12"), ("M6_10", "M13"), ("M12", "M13"),
       ("M11", "M11_toi_uu"), ("M11_toi_uu", "M13")]


# ---------- Đối chứng dùng thư viện ----------
class LogisticSklearn:
    """M12: Logistic Regression của scikit-learn, tham số mặc định (C = 1), tối đa 2.000 vòng lặp."""

    def __init__(self, C=1.0, so_vong=2000):
        self.C, self.so_vong = C, so_vong

    def fit(self, X, y):
        self.mo_hinh_ = LogisticRegression(C=self.C, max_iter=self.so_vong).fit(X, y)
        return self

    def log_xac_suat(self, X):
        z = self.mo_hinh_.decision_function(X)
        return -np.logaddexp(0, np.column_stack([z, -z]))


class RungNgauNhien:
    """M13: Random Forest 300 cây, tối thiểu 5 mẫu mỗi lá. Chỉ cho xác suất nên phải lấy log có chặn."""

    def __init__(self, so_cay=300, mau_moi_la=5, seed=SEED):
        self.so_cay, self.mau_moi_la, self.seed = so_cay, mau_moi_la, seed

    def fit(self, X, y):
        self.mo_hinh_ = RandomForestClassifier(self.so_cay, min_samples_leaf=self.mau_moi_la, n_jobs=-1,
                                               random_state=self.seed).fit(X, y)
        self.mo_hinh_.set_params(n_jobs=1)  # cộng cây theo thứ tự cố định, chạy lại ra đúng từng bit
        return self

    def log_xac_suat(self, X):
        return log_tu_xac_suat(self.mo_hinh_.predict_proba(X)[:, 1])


TAO = {"M11": NaiveBayesHonHop,
       "M12": lambda: QuyTrinh(TienXuLySo("log1p"), LogisticSklearn()),
       "M13": lambda: QuyTrinh(TienXuLySo("goc"), RungNgauNhien())}


# ---------- Tối ưu luân phiên cho M11 ----------
class MucTieu:
    """J(a, v): trung bình Log Loss 5 fold của M11 với alpha = 10^a, var_smoothing = 10^v.

    Phân nhóm, Yeo-Johnson và biên khoảng không phụ thuộc hai tham số nên lấy lại từ các mô hình
    M11 đã fit. Hai nhóm biến độc lập nhau trong điểm log: đổi a chỉ phải tính lại phần phân loại,
    đổi v chỉ phải tính lại phần Gaussian.
    """

    def __init__(self, X, y, cac_fold, mo_hinh):
        self.fold = []
        for (hoc, kd), m in zip(cac_fold, mo_hinh):
            (cg, tg, _), (cc, tc, mc) = m.phan_
            self.fold.append({
                "yh": y.iloc[hoc], "yk": y.iloc[kd], "k": mc.k,
                "G": (tg.transform(X.iloc[hoc][cg]), tg.transform(X.iloc[kd][cg])),
                "C": (tc.transform(X.iloc[hoc][cc]), tc.transform(X.iloc[kd][cc]))})
        self.gaussian = cache(lambda v: [
            GaussianNB(10.0 ** v).fit(f["G"][0], f["yh"]).log_hop_ly(f["G"][1]) for f in self.fold])
        self.phan_loai = cache(lambda a: [
            CategoricalNB(f["k"], 10.0 ** a).fit(f["C"][0], f["yh"]).log_hop_ly(f["C"][1]) for f in self.fold])
        self.so_lan_goi = 0

    def __call__(self, a, v):
        self.so_lan_goi += 1
        return np.mean([log_loss(f["yk"], log_softmax(log_tien_nghiem(f["yh"]) + g + c))
                        for f, g, c in zip(self.fold, self.gaussian(float(v)), self.phan_loai(float(a)))])


def toi_uu_mot_bien(ham, luoi):
    """Lưới rồi Brent có chặn của scipy quanh điểm lưới tốt nhất. Trả về (t, J, nghiệm có ở biên không).

    Điểm lưới tốt nhất nằm ở đầu mút của miền thì giữ nguyên và báo là nghiệm biên, không gọi Brent.
    """
    gia_tri = [ham(t) for t in luoi]
    i = int(np.argmin(gia_tri))
    if i in (0, len(luoi) - 1):
        return float(luoi[i]), gia_tri[i], True
    kq = minimize_scalar(ham, bounds=(luoi[i - 1], luoi[i + 1]), method="bounded",
                         options={"xatol": XATOL, "maxiter": 100})
    return (float(kq.x), float(kq.fun), False) if kq.fun < gia_tri[i] else (float(luoi[i]), gia_tri[i], False)


def toi_uu_luan_phien(J, a=0.0, v=-9.0):
    """Lần lượt cố định một tham số, tối ưu tham số kia; dừng khi một vòng giảm dưới 10^-4."""
    truoc = J(a, v)
    dong = [{"vong": 0, "log10_alpha": a, "log10_var_smoothing": v, "log_loss": truoc,
             "alpha_o_bien": 0, "var_smoothing_o_bien": 0, "so_lan_goi_ham": J.so_lan_goi}]
    for vong in range(1, SO_VONG + 1):
        a, _, bien_a = toi_uu_mot_bien(lambda t: J(t, v), LUOI_ALPHA)
        v, sau, bien_v = toi_uu_mot_bien(lambda t: J(a, t), LUOI_VS)
        dong.append({"vong": vong, "log10_alpha": a, "log10_var_smoothing": v, "log_loss": sau,
                     "alpha_o_bien": int(bien_a), "var_smoothing_o_bien": int(bien_v),
                     "so_lan_goi_ham": J.so_lan_goi})
        if truoc - sau < GIAM_TOI_THIEU:
            break
        truoc = sau
    return a, v, pd.DataFrame(dong)


def luoi_hai_chieu(J):
    """Log Loss trên toàn bộ lưới alpha x var_smoothing, để kiểm tra nghiệm luân phiên."""
    return pd.DataFrame([{"log10_alpha": a, "log10_var_smoothing": v, "log_loss": J(a, v)}
                         for a in LUOI_ALPHA for v in LUOI_VS])


# ---------- Bảng so sánh ----------
def bang_nhom_bien(X, mo_hinh):
    """Mỗi biến thuộc nhóm Gaussian ở bao nhiêu trong 5 fold."""
    return pd.DataFrame({"bien": X.columns, "so_fold_gaussian": [
        sum(c in m.cot_gaussian_ for m in mo_hinh) for c in X]})


def bang_moi_mo_hinh(kq):
    """Chỉ số từng fold của mọi mô hình ngày 7-10: đọc lại từ results/ và ghép với lần chạy này."""
    cu = [pd.read_csv(GOC_REPO / "results" / t / "chi_so_fold.csv") for t in ("m0", "gaussian", "categorical")]
    return pd.concat([*cu, gop(kq)], ignore_index=True)


def main():
    X, y, cac_fold = doc_train_cv("M11, M12, M13")
    kq = {ma: chay_cv(X, y, cac_fold, tao) for ma, tao in TAO.items()}
    J = MucTieu(X, y, cac_fold, kq["M11"].mo_hinh)
    a, v, vet = toi_uu_luan_phien(J)
    kq["M11_toi_uu"] = chay_cv(X, y, cac_fold, lambda: NaiveBayesHonHop(10 ** a, 10 ** v))
    moi = bang_moi_mo_hinh(kq)
    tb = moi.groupby("cau_hinh")[["log_loss", "log_loss_chan", "accuracy", "macro_f1", "roc_auc",
                                  "brier", "ece"]].mean().loc[SO_SANH].reset_index()
    luu_ket_qua(THU_MUC_KET_QUA, kq, {
        "bang_so_sanh.csv": tb, "hieu_theo_fold.csv": hieu_theo_fold(moi, CAP),
        "muc_tu_tin.csv": bang_tu_tin(kq), "nhom_bien.csv": bang_nhom_bien(X, kq["M11"].mo_hinh),
        "m11_luan_phien.csv": vet, "m11_luoi_hai_chieu.csv": luoi_hai_chieu(J)})


if __name__ == "__main__":
    main()
