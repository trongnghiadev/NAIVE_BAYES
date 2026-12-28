"""Chạy Gaussian NB với bốn cách tiền xử lý: M1, M1b, M2, M3 (đề cương 5.2).

Chạy: docker compose run --rm lab python src/run_gaussian.py
Sinh: results/gaussian/ (chỉ dùng train)
"""

import numpy as np
import pandas as pd
from sklearn import naive_bayes as sk

from data import GOC_REPO
from evaluation import (QuyTrinh, bang_tu_tin, chay_cv, doc_train_cv, gop, hieu_theo_fold, log_loss,
                        log_tu_xac_suat, luu_ket_qua)
from naive_bayes import GaussianNB
from preprocessing import ChuanHoa, TienXuLySo

THU_MUC_KET_QUA = GOC_REPO / "results" / "gaussian"
CAU_HINH = {"M1": "goc", "M1b": "chuan_hoa", "M2": "log1p", "M3": "yeo_johnson"}
# M1 -> M1b: chuẩn hóa. M1b -> M2, M1b -> M3: phép biến đổi, vì M2 và M3 cũng chuẩn hóa.
CAP = [("M1", "M1b"), ("M1", "M3"), ("M1b", "M2"), ("M1b", "M3"), ("M2", "M3")]


def tao(ma, var_smoothing=1e-9):
    """Quy trình chưa fit của một cấu hình."""
    return QuyTrinh(TienXuLySo(CAU_HINH[ma]), GaussianNB(var_smoothing))


def bang_lam_tron(X, cac_fold, ket_qua):
    """Lượng cộng thêm epsilon so với phương sai từng biến trên phần học."""
    dong = []
    for ma, kq in ket_qua.items():
        for k, ((hoc, _), m) in enumerate(zip(cac_fold, kq.mo_hinh), 1):
            ps = np.var(m.tien_xu_ly.transform(X.iloc[hoc]).to_numpy(dtype=float), axis=0)
            dong.append({"cau_hinh": ma, "fold": k, "epsilon": m.mo_hinh.epsilon_,
                         "so_bien_phuong_sai_duoi_epsilon": int((ps < m.mo_hinh.epsilon_).sum())})
    return pd.DataFrame(dong)


def kiem_tra_tuong_duong(X, y, cac_fold, cac_s=(1e-9, 1e-3, 1e-1, 1.0)):
    """Kiểm tra số chứng minh ở đề cương 4.4, trên fold 1, chuẩn hóa CẢ 58 biến.

    A: chuẩn hóa mọi biến rồi làm trơn chung với var_smoothing = s.
    B: dữ liệu gốc, cộng riêng s * Var(X_i) vào phương sai của biến i.
    """
    hoc, kd = cac_fold[0]
    H, K, yh = X.iloc[hoc], X.iloc[kd], y.iloc[hoc]
    ch, dong = ChuanHoa().fit(H), []
    for s in cac_s:
        a = GaussianNB(s).fit(ch.transform(H), yh).log_xac_suat(ch.transform(K))
        b = GaussianNB(0).fit(H, yh)
        b.phuong_sai_ = b.phuong_sai_ + s * H.to_numpy(dtype=float).var(axis=0)
        lech = np.abs(np.exp(a) - np.exp(b.log_xac_suat(K))).max()
        dong.append({"s": f"{s:g}", "lech_xac_suat_lon_nhat": f"{lech:.1e}"})
    return pd.DataFrame(dong)


def doi_chieu_sklearn(X, y, cac_fold, ket_qua):
    """So với GaussianNB của scikit-learn trên cùng dữ liệu đã tiền xử lý, cả 5 fold.

    log_loss_chan tính từ hai bộ xác suất gần trùng nhau vẫn có thể khác nhau: scikit-learn lấy
    exp(s_c - logsumexp(s)), sai số làm tròn của s_c cỡ |s_c| * 2e-16 đủ biến 1 - 1e-14 thành đúng
    1, và khi đoán sai, mức phạt nhảy từ 32 lên 36,04. Log Loss trong miền log không bị việc này.
    """
    dong = []
    for ma, kq in ket_qua.items():
        lech, chan, p1 = [], [], [0, 0]
        for (hoc, kd), m in zip(cac_fold, kq.mo_hinh):
            H, K = m.tien_xu_ly.transform(X.iloc[hoc]), m.tien_xu_ly.transform(X.iloc[kd])
            p_sk = sk.GaussianNB().fit(H, y.iloc[hoc]).predict_proba(K)
            p = np.exp(m.mo_hinh.log_xac_suat(K))
            lech.append(np.abs(p - p_sk).max())
            chan.append(log_loss(y.iloc[kd], log_tu_xac_suat(p_sk[:, 1])))
            p1 = [p1[0] + int((p[:, 1] == 1).sum()), p1[1] + int((p_sk[:, 1] == 1).sum())]
        dong.append({"cau_hinh": ma, "lech_xac_suat_lon_nhat": f"{max(lech):.1e}",
                     "log_loss_chan": kq.chi_so["log_loss_chan"].mean(),
                     "log_loss_chan_tu_p_sklearn": np.mean(chan),
                     "so_bai_p_bang_1": p1[0], "so_bai_p_bang_1_sklearn": p1[1]})
    return pd.DataFrame(dong)


def bang_dong_gop(X, cac_fold, ket_qua):
    """|log P(x_i|1) - log P(x_i|0)| của từng biến trên fold 1: trung bình và lớn nhất.

    Đây là phần biến i đóng góp vào log-odds, nên cho biết biến nào quyết định dự đoán.
    """
    dong = []
    for ma, kq in ket_qua.items():
        m = kq.mo_hinh[0]
        K, g = m.tien_xu_ly.transform(X.iloc[cac_fold[0][1]]).to_numpy(dtype=float), m.mo_hinh
        L = [-0.5 * (np.log(2 * np.pi * v) + (K - mu) ** 2 / v)
             for mu, v in zip(g.trung_binh_, g.phuong_sai_)]
        d = np.abs(L[1] - L[0])
        dong.append(pd.DataFrame({"cau_hinh": ma, "bien": X.columns,
                                  "trung_binh": d.mean(axis=0), "lon_nhat": d.max(axis=0)}))
    return pd.concat(dong, ignore_index=True)


def main():
    X, y, cac_fold = doc_train_cv("Gaussian NB: M1, M1b, M2, M3")
    kq = {ma: chay_cv(X, y, cac_fold, lambda: tao(ma)) for ma in CAU_HINH}
    luu_ket_qua(THU_MUC_KET_QUA, kq, {
        "hieu_theo_fold.csv": hieu_theo_fold(gop(kq), CAP), "muc_tu_tin.csv": bang_tu_tin(kq),
        "doi_chieu_sklearn.csv": doi_chieu_sklearn(X, y, cac_fold, kq),
        "dong_gop_bien.csv": bang_dong_gop(X, cac_fold, kq),
        "lam_tron.csv": bang_lam_tron(X, cac_fold, kq),
        "tuong_duong.csv": kiem_tra_tuong_duong(X, y, cac_fold)})


if __name__ == "__main__":
    main()
