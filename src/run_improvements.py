"""Đánh giá hai cải tiến của weighted_nb.py trên TRAIN. Thí nghiệm khám phá, làm sau khi đã chấm tập kiểm tra.

Hai cách chấm, đều chỉ dùng 31.714 bài train:
* 5 fold đã khóa. Mọi lựa chọn (T, lam, w, bảng từ) nằm trong phần học của từng fold.
* Theo thời gian: train xếp theo ngày, chia sáu khối; học khối 1..k, chấm khối k+1. Không phải T1 hay T2.

Bốn tiến trình chạy song song, khoảng 3 phút. Kế hoạch và tiêu chí ghi trước khi chạy: report/25_thu_nghiem_cai_tien.md.

Chạy: docker compose run --rm lab python src/run_improvements.py
Sinh: results/cai_tien/
"""

import os

os.environ.update(OMP_NUM_THREADS="2", OPENBLAS_NUM_THREADS="2")  # trước khi nạp NumPy; số luồng đổi chữ số thứ sáu

from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context

import numpy as np
import pandas as pd

from calibration import log_p_tu_log_odds
from data import GOC_REPO, ghi_csv
from eda import CHU, MAU, plt, so_vn
from evaluation import chay_cv, chi_so, doc_train_cv, hieu_theo_fold, luu_ket_qua
from hypothesis_tests import bootstrap, khoang_tin_cay, thanh_phan
from preprocessing import TienXuLySo
from run_final import cac_cua_so
from run_mixed_controls import TAO, LogisticSklearn, RungNgauNhien
from run_optimization import luu_hinh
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


def bang_cap(d, khoi=None, cac_cap=(("chính", CAP_CHINH), ("phụ", CAP_PHU))):
    """Hiệu b - a trên dự đoán gộp và khoảng tin cậy bootstrap 95%; d là {mã: (y, log-odds)}."""
    tp = {}
    for ma, (y, z) in d.items():
        lp = log_p_tu_log_odds(z)
        tp[ma] = thanh_phan(y, z >= 0, lp[:, 1], lp[:, 0])
    b = dict(zip(tp, bootstrap(list(tp.values()), SO_LAN_BOOTSTRAP, np.random.default_rng(SEED), khoi)))
    goc = {ma: chi_so(y, log_p_tu_log_odds(z)) for ma, (y, z) in d.items()}
    dong = []
    for loai, cap in cac_cap:
        for a, c in cap:
            for cs in ("macro_f1", "log_loss"):
                duoi, tren = khoang_tin_cay(b[c][cs] - b[a][cs])
                dong.append({"loai": loai, "a": a, "b": c, "chi_so": cs, "hieu": goc[c][cs] - goc[a][cs], "duoi": duoi, "tren": tren})
    return pd.DataFrame(dong)


def mot_viec(viec):
    """Một cấu hình theo một cách chấm: "5_fold", "thoi_gian" (SO_KHOI khối) hoặc số khối. Dữ liệu nằm trong DL, được tiến trình con thừa hưởng khi fork."""
    ma, cach = viec
    X, y, cac_fold, mo_ta = DL["du_lieu"]
    tao = DL["cau_hinh"][ma]
    if cach == "5_fold":
        k = chay_cv(X, y, cac_fold, tao)
        k.mo_hinh = k.mo_hinh if ma.startswith("C") else []  # rừng 300 cây quá nặng để chuyển về
        return k
    dong = []
    for i, (Xh, yh, Xk, yk, mt) in enumerate(cac_cua_so(X, y, mo_ta, SO_KHOI if cach == "thoi_gian" else cach), 1):
        m = tao().fit(Xh, yh)
        lp = m.log_xac_suat(Xk)
        dong.append(pd.DataFrame({"cua_so": i, "so_bai_hoc": len(Xh), "ty_le_popular_hoc": yh.mean(), "y": yk.to_numpy(),
                                  "timedelta": mt["timedelta"].to_numpy(), "z": lp[:, 1] - lp[:, 0], "lam": getattr(m, "lam_", np.nan)}))
    return pd.concat(dong, ignore_index=True)


DL = {}


def bang_thoi_gian(tg):
    """Chỉ số từng cửa sổ và khi gộp cả năm cửa sổ; tg là {mã: dự đoán}."""
    dong = []
    for ma, d in tg.items():
        for k, g in [*d.groupby("cua_so"), ("gộp", d)]:
            them = {"so_bai_hoc": 0, "ty_le_popular_hoc": np.nan} if k == "gộp" else dict(g.iloc[0][["so_bai_hoc", "ty_le_popular_hoc"]])
            dong.append({"cua_so": str(k), "cau_hinh": ma, **them, "so_bai_cham": len(g), "ty_le_popular_cham": g["y"].mean(),
                         "ty_le_doan_popular": (g["z"] >= 0).mean(), **chi_so(g["y"], log_p_tu_log_odds(g["z"]))})
    return pd.DataFrame(dong).astype({"so_bai_hoc": int})


def cap_thoi_gian(tg, tu_cua_so=1):
    tg = {ma: d[d["cua_so"] >= tu_cua_so] for ma, d in tg.items()}
    return bang_cap({ma: (d["y"].to_numpy(), d["z"].to_numpy()) for ma, d in tg.items()}, tg["C0"]["timedelta"])


def ve(bang, tg):
    """Trái: Log Loss 5 fold. Phải: Log Loss theo cửa sổ thời gian."""
    hinh, (a, b) = plt.subplots(1, 2, figsize=(9.5, 3.6), layout="constrained", width_ratios=(1, 1.15))
    ten = {"C0": "C0: mô hình cuối", "C1": "C1: + trọng số", "C2": "C2: + tiêu đề", "C3": "C3: cả hai", "M12": "M12: Logistic Regression", "M13": "M13: Random Forest"}
    mau = {"C0": MAU[0], "C1": MAU[1], "M12": CHU, "M13": "#808080"}
    for i, ma in enumerate(ten):
        v = bang.loc[bang["cau_hinh"] == ma, "log_loss"]
        a.plot(v, [i] * len(v), "o", color=mau.get(ma, "#b0b0b0"), markersize=4, alpha=0.45, markeredgewidth=0)
        a.plot(v.mean(), i, "D", color=mau.get(ma, "#b0b0b0"), markersize=7)
        a.annotate(so_vn(v.mean(), 3), (v.mean(), i), (0, 8), textcoords="offset points", ha="center")
    a.set_yticks(range(len(ten)), ten.values())
    a.set_ylim(len(ten) - 0.5, -0.7)
    a.set(xlabel="Log Loss (thấp là tốt)", title="5 fold: thoi là trung bình")
    a.set_xticks(np.arange(0.60, 0.641, 0.01))
    a.grid(axis="x")
    for (ma, m), net, dau in zip(mau.items(), ("-", "-", "--", ":"), "os^v"):
        d = tg[(tg["cau_hinh"] == ma) & (tg["cua_so"] != "gộp")]
        b.plot(d["cua_so"].astype(int), d["log_loss"], net, marker=dau, color=m, markersize=5, label=ten[ma])
    b.set(xlabel="Cửa sổ, từ cũ đến mới", ylabel="Log Loss", title="Theo thời gian")
    b.set_xticks(range(1, SO_KHOI))
    b.legend(frameon=False)
    b.grid(axis="y")
    for truc in (a.xaxis, b.yaxis):
        truc.set_major_formatter(lambda v, _: so_vn(v, 2))
    return hinh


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
    DL.update(du_lieu=(X, y, cac_fold, doc_mo_ta_train()), cau_hinh=cau_hinh(doc_tieu_de_train()))
    viec = [(ma, cach) for cach in ("5_fold", "thoi_gian") for ma in DL["cau_hinh"]]
    with ProcessPoolExecutor(4, mp_context=get_context("fork")) as ho:
        ra = dict(zip(viec, ho.map(mot_viec, viec)))
    kq, tg = ({ma: ra[ma, cach] for ma in DL["cau_hinh"]} for cach in ("5_fold", "thoi_gian"))
    bang = pd.concat([k.chi_so.assign(cau_hinh=ma) for ma, k in kq.items()])
    b_tg = bang_thoi_gian(tg)
    luu_ket_qua(THU_MUC_KET_QUA, kq, {
        "hieu_theo_fold.csv": hieu_theo_fold(bang, CAP_CHINH + CAP_PHU),
        "cap_5_fold.csv": bang_cap({ma: (y.to_numpy(), k.du_doan["log_odds"].to_numpy()) for ma, k in kq.items()}),
        "thoi_gian_cua_so.csv": b_tg, "cap_thoi_gian.csv": cap_thoi_gian(tg),
        "cap_thoi_gian_tu_cua_so_2.csv": cap_thoi_gian(tg, 2),  # nghĩ ra SAU khi thấy cửa sổ 1 khác hẳn
        "tham_so.csv": bang_tham_so(kq), "trong_so_C3.csv": bang_trong_so(kq),
        "chon_lam.csv": pd.DataFrame([{"cau_hinh": ma, "fold": k, "lam": lam, "log_loss_trong": J} for ma in ("C1", "C3")
                                      for k, m in enumerate(kq[ma].mo_hinh, 1) for lam, J in zip(m.luoi, m.J_lam_)]),
        "tu_tieu_bieu.csv": bang_tu(kq["C3"].mo_hinh[0])}, luu_du_doan=["C1", "C2", "C3"])
    doc = lambda ten: pd.read_csv(THU_MUC_KET_QUA / ten)  # noqa: E731
    luu_hinh(THU_MUC_KET_QUA, {"cai_tien": ve(doc("chi_so_fold.csv"), doc("thoi_gian_cua_so.csv"))})


if __name__ == "__main__":
    main()
