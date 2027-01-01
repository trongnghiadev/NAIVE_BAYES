"""Đánh giá hai cải tiến của weighted_nb.py trên TRAIN. Thí nghiệm khám phá, làm sau khi đã chấm tập kiểm tra.

Hai cách chấm, đều chỉ dùng 31.714 bài train:
* 5 fold đã khóa. Mọi lựa chọn (T, lam, w, bảng từ) nằm trong phần học của từng fold.
* Theo thời gian: train xếp theo ngày, chia sáu khối; học khối 1..k, chấm khối k+1. Không phải T1 hay T2.

Kế hoạch và tiêu chí ghi trước khi chạy: report/25_thu_nghiem_cai_tien.md.

Chạy: docker compose run --rm lab python src/run_improvements.py
Sinh: results/cai_tien/
"""

import numpy as np
import pandas as pd

from calibration import log_p_tu_log_odds
from data import GOC_REPO, ghi_csv
from evaluation import chay_cv, chi_so, doc_train_cv, hieu_theo_fold, luu_ket_qua
from hypothesis_tests import bootstrap, khoang_tin_cay, thanh_phan
from preprocessing import TienXuLySo
from run_final import cac_cua_so
from run_mixed_controls import TAO, LogisticSklearn, RungNgauNhien
from split import SEED, doc_mo_ta_train
from weighted_nb import DoiChungThemTieuDe, NBCaiTien, doc_tieu_de_train

THU_MUC_KET_QUA = GOC_REPO / "results" / "cai_tien"
SO_KHOI, SO_LAN_BOOTSTRAP = 6, 1000
CAP_CHINH = [("C0", "C1"), ("C0", "C2"), ("C1", "C3")]
CAP_PHU = [("C0", "C3"), ("C3", "M12"), ("C3", "M12_TD"), ("C3", "M13"), ("C3", "M13_TD")]


def cau_hinh(td):
    return {"C0": NBCaiTien, "C1": lambda: NBCaiTien(True), "C2": lambda: NBCaiTien(False, td), "C3": lambda: NBCaiTien(True, td),
            "M12": TAO["M12"], "M12_TD": lambda: DoiChungThemTieuDe(lambda: TienXuLySo("log1p"), LogisticSklearn, td),
            "M13": TAO["M13"], "M13_TD": lambda: DoiChungThemTieuDe(lambda: TienXuLySo("goc"), RungNgauNhien, td)}


def bang_cap(d, khoi=None):
    """Hiệu b - a trên dự đoán gộp và khoảng tin cậy bootstrap 95%; d là {mã: (y, log-odds)}."""
    tp = {}
    for ma, (y, z) in d.items():
        lp = log_p_tu_log_odds(z)
        tp[ma] = thanh_phan(y, z >= 0, lp[:, 1], lp[:, 0])
    b = dict(zip(tp, bootstrap(list(tp.values()), SO_LAN_BOOTSTRAP, np.random.default_rng(SEED), khoi)))
    goc = {ma: chi_so(y, log_p_tu_log_odds(z)) for ma, (y, z) in d.items()}
    dong = []
    for loai, cap in (("chính", CAP_CHINH), ("phụ", CAP_PHU)):
        for a, c in cap:
            for cs in ("macro_f1", "log_loss"):
                duoi, tren = khoang_tin_cay(b[c][cs] - b[a][cs])
                dong.append({"loai": loai, "a": a, "b": c, "chi_so": cs, "hieu": goc[c][cs] - goc[a][cs], "duoi": duoi, "tren": tren})
    return pd.DataFrame(dong)


def chay_thoi_gian(X, y, mo_ta, ch):
    """(chỉ số từng cửa sổ và gộp, bảng cặp trên dự đoán gộp với khối bootstrap là ngày)."""
    dong, z, yy, ngay = [], {ma: [] for ma in ch}, [], []
    for i, (Xh, yh, Xk, yk, mt) in enumerate(cac_cua_so(X, y, mo_ta, SO_KHOI), 1):
        yy.append(yk.to_numpy())
        ngay.append(mt["timedelta"].to_numpy())
        for ma, tao in ch.items():
            lp = tao().fit(Xh, yh).log_xac_suat(Xk)
            z[ma].append(lp[:, 1] - lp[:, 0])
            dong.append({"cua_so": str(i), "so_bai_hoc": len(Xh), "cau_hinh": ma, **chi_so(yk, lp)})
    yy, ngay, z = np.concatenate(yy), np.concatenate(ngay), {ma: np.concatenate(v) for ma, v in z.items()}
    dong += [{"cua_so": "gộp", "so_bai_hoc": 0, "cau_hinh": ma, **chi_so(yy, log_p_tu_log_odds(v))} for ma, v in z.items()]
    return pd.DataFrame(dong), bang_cap({ma: (yy, v) for ma, v in z.items()}, ngay)


def bang_tham_so(kq):
    return pd.DataFrame([{"cau_hinh": ma, "fold": k, "T": m.T_, "lam": getattr(m, "lam_", np.nan), "b": m.b_, "so_w_am": int((m.w_ < 0).sum()),
                          "w_nho_nhat": m.w_.min(), "w_lon_nhat": m.w_.max(), "so_buoc_newton": getattr(m, "so_buoc_", 0),
                          "so_tu": len(m.nen_[1].r_) if m.nen_[1] else 0}
                         for ma in ("C0", "C1", "C2", "C3") for k, m in enumerate(kq[ma].mo_hinh, 1)])


def bang_trong_so(kq, ma="C3"):
    b = pd.DataFrame({f"fold_{k}": pd.Series(m.w_, m.cot_) for k, m in enumerate(kq[ma].mo_hinh, 1)})
    return b.assign(trung_binh=b.mean(axis=1)).rename_axis("dac_trung").reset_index().sort_values("trung_binh", ascending=False)


def bang_tu(m, so_tu=15, so_lan=50):
    """Các từ nghiêng mạnh nhất về mỗi lớp, chỉ xét từ gặp ít nhất so_lan lần ở phần học."""
    b = m.nen_[1].dem_.assign(r=m.nen_[1].r_).rename(columns={0: "so_lan_unpopular", 1: "so_lan_popular"})
    b = b[b["so_lan_unpopular"] + b["so_lan_popular"] >= so_lan].sort_values("r")
    return pd.concat([b.head(so_tu), b.tail(so_tu)]).rename_axis("tu").reset_index()


def main():
    X, y, cac_fold = doc_train_cv("Thử nghiệm cải tiến")
    ch, mo_ta = cau_hinh(doc_tieu_de_train()), doc_mo_ta_train()
    kq = {ma: chay_cv(X, y, cac_fold, tao) for ma, tao in ch.items()}
    bang = pd.concat([k.chi_so.assign(cau_hinh=ma) for ma, k in kq.items()])
    tg, tg_cap = chay_thoi_gian(X, y, mo_ta, ch)
    luu_ket_qua(THU_MUC_KET_QUA, kq, {
        "hieu_theo_fold.csv": hieu_theo_fold(bang, CAP_CHINH + CAP_PHU),
        "cap_5_fold.csv": bang_cap({ma: (y.to_numpy(), k.du_doan["log_odds"].to_numpy()) for ma, k in kq.items()}),
        "thoi_gian_cua_so.csv": tg, "cap_thoi_gian.csv": tg_cap, "tham_so.csv": bang_tham_so(kq), "trong_so_C3.csv": bang_trong_so(kq),
        "chon_lam.csv": pd.DataFrame([{"cau_hinh": ma, "fold": k, "lam": lam, "log_loss_trong": J} for ma in ("C1", "C3")
                                      for k, m in enumerate(kq[ma].mo_hinh, 1) for lam, J in zip(m.luoi, m.J_lam_)]),
        "tu_tieu_bieu.csv": bang_tu(kq["C3"].mo_hinh[0])}, luu_du_doan=["C1", "C2", "C3"])


if __name__ == "__main__":
    main()
