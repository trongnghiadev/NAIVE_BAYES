"""Học lại mỗi 30 ngày: lợi thế của mô hình mới có còn khi được cập nhật đều không? (report/27, mục 3)

Khám phá, dùng toàn bộ tập huấn luyện; không đọc tập kiểm tra, T1, T2.
Chạy: docker compose run --rm lab python src/run_research_monthly.py
Sinh: results/nghien_cuu/hang_thang_tong_hop.csv, hang_thang_tung_ky.csv
"""

import run_research as rr  # đặt số luồng trước khi nạp NumPy

from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context

import numpy as np
import pandas as pd

from calibration import log_p_tu_log_odds
from data import ghi_csv
from evaluation import chi_so
from hypothesis_tests import bootstrap, khoang_tin_cay, thanh_phan
from research_nb import ty_le_gan_day, ty_le_nen
from split import doc_mo_ta_train, doc_phan

KY, BO_DAU, TRE = 30, 90, (0, 30)
MO_HINH, NEN = ("C0", "TB_3", "M13", "GBM_HB"), ("", "+N50", "+G60")
DL = {}


def cac_ky(ngay, tre, dai=KY):
    """[(kỳ, vị trí học, vị trí chấm)]: chấm dai ngày, học mọi bài cũ hơn ngày đầu kỳ ít nhất tre ngày."""
    t = ngay.max() - np.asarray(ngay, dtype=np.float64)  # 0 là ngày cũ nhất
    return [(k, np.flatnonzero(t < a - tre), np.flatnonzero((t >= a) & (t < a + dai)))
            for k, a in enumerate(np.arange(BO_DAU, t.max() + 1, dai), 1)]


def mot_lan(viec):
    ma, tre, (ky, hoc, kd) = viec
    X, y, ngay = DL["bo_bien"][ma], *DL["y_ngay"]
    z = rr.CAU_HINH[ma]().fit(X.iloc[hoc], y.iloc[hoc], ngay.iloc[hoc]).log_odds(X.iloc[kd])
    return pd.DataFrame({"goc": ma, "tre": tre, "ky": ky, "vi_tri": kd, "ngay": ngay.iloc[kd].to_numpy(), "y": y.iloc[kd].to_numpy(), "z": z,
                         "pi": y.iloc[hoc].mean(), "gan": ty_le_gan_day(ngay.iloc[kd], ngay.iloc[hoc], y.iloc[hoc])})


def main():
    X, y = doc_phan("train")
    ngay = doc_mo_ta_train()["timedelta"]
    goc = [g for m in MO_HINH for g in rr.TRUNG_BINH.get(m, (m,))]
    DL.update(y_ngay=(y, ngay), bo_bien={m: rr.bo_bien(X, ngay, m) for m in goc})
    with ProcessPoolExecutor(7, mp_context=get_context("fork")) as ho:
        d = pd.concat(ho.map(mot_lan, [(m, tre, k) for m in goc for tre in TRE for k in cac_ky(ngay, tre)]))
    tong, tung = [], []
    for tre in TRE:
        tp, ll_ky = {}, {}
        for m in MO_HINH:
            bs = [d[(d["goc"] == g) & (d["tre"] == tre)].reset_index(drop=True) for g in rr.TRUNG_BINH.get(m, (m,))]
            b = bs[0].assign(z=np.mean([x["z"] for x in bs], axis=0))
            for e in NEN:
                z = {"": b["z"], "+N50": ty_le_nen(b["z"], b["pi"]), "+G60": ty_le_nen(b["z"], b["pi"], b["gan"])}[e].to_numpy()
                lp = log_p_tu_log_odds(z)
                tp[m + e] = thanh_phan(b["y"], z >= 0, lp[:, 1], lp[:, 0])
                ll_ky[m + e] = pd.Series(tp[m + e][:, 4]).groupby(b["ky"]).mean()
                tong.append({"tre": tre, "cau_hinh": m + e, "so_bai": len(b)} | {k: v for k, v in chi_so(b["y"], lp).items() if k in ("macro_f1", "roc_auc", "log_loss")})
                tung += [{"tre": tre, "cau_hinh": m + e, "ky": k, "so_bai": len(g), "ty_le_hoc": g["pi"].iloc[0], "ty_le_cham": g["y"].mean(), "log_loss": ll_ky[m + e][k]}
                         for k, g in b.groupby("ky")]
        bt = dict(zip(tp, bootstrap(list(tp.values()), 9999, np.random.default_rng(2027), b["ngay"])))
        for r in tong[-len(tp):]:
            m = r["cau_hinh"]
            for c in ("log_loss", "macro_f1"):
                r[f"{c}_tru_C0_duoi"], r[f"{c}_tru_C0_tren"] = khoang_tin_cay(bt[m][c] - bt["C0"][c])
            r["so_ky_tot_hon_C0"], r["so_ky"] = int((ll_ky[m] < ll_ky["C0"]).sum()), len(ll_ky[m])
    for ten, b in (("tong_hop", pd.DataFrame(tong)), ("tung_ky", pd.DataFrame(tung))):
        ghi_csv(b.round({c: 6 for c in b.select_dtypes("float")}), rr.THU_MUC / f"hang_thang_{ten}.csv")
    print(pd.DataFrame(tong).round(4).to_string(index=False))
    t = pd.DataFrame(tung)
    print(t[(t["tre"] == 0) & t["cau_hinh"].isin(["C0", "TB_3", "TB_3+N50", "GBM_HB"])].pivot(index=["ky", "so_bai", "ty_le_hoc", "ty_le_cham"], columns="cau_hinh", values="log_loss").round(3).to_string())


if __name__ == "__main__":
    main()
