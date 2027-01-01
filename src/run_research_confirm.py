"""Xác nhận phương án được chọn ở vòng nghiên cứu (report/27) trên 30% tập huấn luyện để riêng.

Mọi mô hình chỉ học từ phần phát triển. Hai cách: "ngau_nhien" học toàn bộ phần phát triển, chấm toàn bộ phần xác nhận;
"thoi_gian" chia 6 khối theo ngày, học bài phát triển ở các khối cũ, chấm bài xác nhận ở khối kế tiếp.
Kiểm định (Holm trên bốn kiểm định) chỉ cho cặp C0 - phương án chọn; các mô hình khác là mốc tham khảo.

Chạy: docker compose run --rm lab python src/run_research_confirm.py
Sinh: results/nghien_cuu/xac_nhan_chi_so.csv, xac_nhan_kiem_dinh.csv, xac_nhan_cua_so.csv
"""

import run_research as rr  # đặt số luồng trước khi nạp NumPy

from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context

import numpy as np
import pandas as pd

from calibration import log_p_tu_log_odds
from data import ghi_csv
from evaluation import chi_so
from hypothesis_tests import bootstrap, hoan_vi_macro_f1, hoan_vi_trung_binh, holm, khoang_tin_cay, thanh_phan
from research_nb import ty_le_nen
from run_final import chia_khoi
from split import doc_mo_ta_train, doc_phan

CHON = "TB_3"  # theo quy tắc chọn trong report/27, commit trước khi chạy
MOC = "C0"
THAM_KHAO = ("TB_3+N50", "C0+N50", "C1", "K20", "K20_S8_HB", "M12", "M13", "GBM", "GBM_HB")
SO_KHOI, SO_LAN, SEED = 6, 9999, 2027
DL = {}


def cac_lan_xac_nhan(ngay, pt, xn):
    """[(cách, lần, vị trí học, vị trí chấm)]; học luôn nằm trong pt, chấm luôn nằm trong xn."""
    k = chia_khoi(ngay, SO_KHOI)
    return [("ngau_nhien", 0, pt, xn)] + [("thoi_gian", j, pt[k[pt] < j], xn[k[xn] == j]) for j in range(1, SO_KHOI)]


def mot_lan(viec):
    ma, (cach, lan, hoc, kd) = viec
    X, y, ngay = DL["bo_bien"][ma], *DL["y_ngay"]
    z = rr.CAU_HINH[ma]().fit(X.iloc[hoc], y.iloc[hoc], ngay.iloc[hoc]).log_odds(X.iloc[kd])
    return pd.DataFrame({"goc": ma, "cach": cach, "lan": lan, "dong_csv": X.index[kd], "ngay": ngay.iloc[kd].to_numpy(),
                         "y": y.iloc[kd].to_numpy(), "z": z, "pi_hoc": y.iloc[hoc].mean()})


def lay(d, ma):
    """Dự đoán của một mã, kể cả đuôi +N50 và mã trung bình."""
    ten, _, duoi = ma.partition("+")
    bs = [d[d["goc"] == m].reset_index(drop=True) for m in rr.TRUNG_BINH.get(ten, (ten,))]
    b = bs[0].assign(z=np.mean([x["z"] for x in bs], axis=0))
    return b.assign(z=ty_le_nen(b["z"], b["pi_hoc"])) if duoi else b


def main():
    X, y = doc_phan("train")
    ngay, (pt, xn) = doc_mo_ta_train()["timedelta"], rr.chia()
    ten = [m.partition("+")[0] for m in (MOC, CHON, *THAM_KHAO)]
    goc = list(dict.fromkeys(g for m in ten for g in rr.TRUNG_BINH.get(m, (m,))))
    DL.update(y_ngay=(y, ngay), bo_bien={m: rr.bo_bien(X, ngay, m) for m in goc})
    with ProcessPoolExecutor(7, mp_context=get_context("fork")) as ho:
        d = pd.concat(ho.map(mot_lan, [(m, l) for m in goc for l in cac_lan_xac_nhan(ngay, pt, xn)]))

    cs, kd, cua_so, rng = [], [], [], np.random.default_rng(SEED)
    for ma in dict.fromkeys((MOC, CHON, *THAM_KHAO)):
        for cach, g in lay(d, ma).groupby("cach"):
            cs.append({"cau_hinh": ma, "cach": cach, "so_bai": len(g)} | chi_so(g["y"], log_p_tu_log_odds(g["z"])))
            if cach == "thoi_gian":
                cua_so += [{"cau_hinh": ma, "cua_so": j, "so_bai": len(h), "ty_le_popular": h["y"].mean()} | chi_so(h["y"], log_p_tu_log_odds(h["z"]))
                           for j, h in g.groupby("lan")]
    for cach in ("ngau_nhien", "thoi_gian"):
        a, b = (g[g["cach"] == cach] for g in (lay(d, MOC), lay(d, CHON)))
        assert (a["dong_csv"].to_numpy() == b["dong_csv"].to_numpy()).all()
        v = a["y"].to_numpy()
        tp = []
        for m in (a, b):
            lp = log_p_tu_log_odds(m["z"].to_numpy())
            tp.append(thanh_phan(v, m["z"].to_numpy() >= 0, lp[:, 1], lp[:, 0]))
        bt = bootstrap(tp, SO_LAN, rng, a["ngay"] if cach == "thoi_gian" else None)
        kq = {"log_loss": hoan_vi_trung_binh(tp[0][:, 4], tp[1][:, 4], SO_LAN, rng),
              "macro_f1": hoan_vi_macro_f1(v, a["z"] >= 0, b["z"] >= 0, SO_LAN, rng)}
        for c, (h, p) in kq.items():
            duoi, tren = khoang_tin_cay(bt[1][c] - bt[0][c])
            kd.append({"cap": f"{MOC} - {CHON}", "cach": cach, "chi_so": c, "hieu": h, "ktc_duoi": duoi, "ktc_tren": tren, "p": p})
    kd = pd.DataFrame(kd)
    kd["p_holm"] = holm(kd["p"])
    ll, f1 = kd[kd["chi_so"] == "log_loss"], kd[kd["chi_so"] == "macro_f1"]
    dat = bool(((ll["hieu"] < 0) & (ll["p_holm"] < 0.05)).all() and not ((f1["hieu"] < 0) & (f1["p_holm"] < 0.05)).any())
    for f, b in (("chi_so", pd.DataFrame(cs)), ("kiem_dinh", kd), ("cua_so", pd.DataFrame(cua_so))):
        b = b.round({c: 6 for c in b.select_dtypes("float")})
        ghi_csv(b, rr.THU_MUC / f"xac_nhan_{f}.csv")
        print(f"--- {f}\n{b.to_string(index=False)}")
    print("KẾT LUẬN:", "được xác nhận" if dat else "KHÔNG được xác nhận")


if __name__ == "__main__":
    main()
