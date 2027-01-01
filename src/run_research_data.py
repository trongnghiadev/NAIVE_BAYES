"""Vòng nghiên cứu về dữ liệu và Naive Bayes thuần (report/28). Khám phá, chỉ dùng TRAIN.

Chạy: docker compose run --rm lab python src/run_research_data.py --chay [mã ...]   (không nêu mã: mọi cấu hình)
      docker compose run --rm lab python src/run_research_data.py --kiem-chung       (30% để riêng, đã mở một lần ở report/27)
Sinh: results/nghien_cuu_du_lieu/
"""

import run_research as rr  # đặt số luồng trước khi nạp NumPy

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from multiprocessing import get_context

import numpy as np
import pandas as pd

import data_nb as dn
from calibration import log_p_tu_log_odds
from data import GOC_REPO, ghi_csv
from evaluation import chi_so
from hypothesis_tests import bootstrap, hoan_vi_macro_f1, hoan_vi_trung_binh, holm, khoang_tin_cay, thanh_phan
from research_nb import Aode, DonBien, MoHinh, Spode
from run_research_monthly import cac_ky
from split import doc_mo_ta_train, doc_phan, doc_url_train

THU_MUC = GOC_REPO / "results" / "nghien_cuu_du_lieu"
DU_DOAN = GOC_REPO / "results" / "nhat_ky" / "nghien_cuu_du_lieu"
CACH_CHAM = ("5_fold", "6_khoi", "hang_thang")
DL = {}


def sh():
    return DL["shares"]


def d(b=10):
    return lambda: DonBien(b)


def sp(b=8):
    return lambda: Spode(b)


def nhan(tao, kieu, h):
    return lambda: dn.NhanKhac(tao, sh(), kieu, h)


def T(*khoi):
    return lambda: MoHinh(list(khoi), "nhiet_do")


def W(*khoi):
    return lambda: MoHinh(list(khoi))


# mã: (nhánh, hàm tạo mô hình, các nhóm biến thêm hoặc bớt)
CAU_HINH = {
    "C0": ("thuan", T(d()), ()), "N_K20": ("thuan", T(d(20)), ()),
    "N_BO15": ("thuan", T(nhan(d(), "bo", 0.15)), ()), "N_BO35": ("thuan", T(nhan(d(), "bo", 0.35)), ()), "N_BO70": ("thuan", T(nhan(d(), "bo", 0.7)), ()),
    "N_MEM2": ("thuan", T(nhan(d(), "mem", 0.2)), ()), "N_MEM5": ("thuan", T(nhan(d(), "mem", 0.5)), ()), "N_MEM10": ("thuan", T(nhan(d(), "mem", 1.0)), ()),
    "N_LOP2": ("thuan", lambda: dn.NBLopCon(sh(), 2), ()), "N_LOP3": ("thuan", lambda: dn.NBLopCon(sh(), 3), ()), "N_LOP5": ("thuan", lambda: dn.NBLopCon(sh(), 5), ()),
    "N_KENH": ("thuan", T(dn.KenhCha), ()), "N_KENH_MEM5": ("thuan", T(nhan(dn.KenhCha, "mem", 0.5)), ()),
    "N_BOTROI": ("thuan", T(d()), ("botroi",)), "N_DB": ("thuan", T(d()), ("db",)), "N_LICH": ("thuan", T(d()), ("lich",)), "N_TD": ("thuan", T(d()), ("td",)),
    # Vòng 2: chọn tập biến từng bước, không học trọng số
    "SEL": ("thuan", lambda: dn.NBChonBien(d()), ()), "SEL20": ("thuan", lambda: dn.NBChonBien(d(20)), ()),
    "SEL20_BO": ("thuan", lambda: dn.NBChonBien(nhan(d(20), "bo", 0.35)), ()), "SEL20_LICH": ("thuan", lambda: dn.NBChonBien(d(20)), ("lich",)),
    "SEL20_HB": ("thuan", lambda: dn.NBChonBien(d(20)), ("hb",)), "SEL20_DH": ("thuan", lambda: dn.NBChonBien(d(20)), ("hb", "db")),
    "SEL20_DH_BO": ("thuan", lambda: dn.NBChonBien(nhan(d(20), "bo", 0.35)), ("hb", "db")),
    "SELSP8": ("thuan", lambda: dn.NBChonBien(sp()), ()), "SELSP8_HB": ("thuan", lambda: dn.NBChonBien(sp()), ("hb",)),
    "AODE8_T": ("thuan", T(lambda: Aode(8)), ()),
    # Vòng 3: ghép các ý có ích
    "SEL20_LICH_BO": ("thuan", lambda: dn.NBChonBien(nhan(d(20), "bo", 0.35)), ("lich",)),
    "SEL20_TAT": ("thuan", lambda: dn.NBChonBien(nhan(d(20), "bo", 0.35)), ("hb", "db", "lich")),
    "SELSP8_TAT": ("thuan", lambda: dn.NBChonBien(nhan(sp(), "bo", 0.35)), ("hb", "db", "lich")),
    "S5_MEM5": ("day_du", W(nhan(d(20), "mem", 0.5), nhan(sp(5), "mem", 0.5)), ("hb",)), "S12_MEM5": ("day_du", W(nhan(d(20), "mem", 0.5), nhan(sp(12), "mem", 0.5)), ()),
    "S8": ("day_du", W(d(20), sp()), ("hb",)), "S8_DB": ("day_du", W(d(20), sp()), ("hb", "db")), "S8_LICH": ("day_du", W(d(20), sp()), ("hb", "lich")),
    "S8_TD": ("day_du", W(d(20), sp()), ("hb", "td")), "S8_MEM5": ("day_du", W(nhan(d(20), "mem", 0.5), nhan(sp(), "mem", 0.5)), ("hb",)),
    "S8_BO35": ("day_du", W(nhan(d(20), "bo", 0.35), nhan(sp(), "bo", 0.35)), ("hb",)), "S8_KENH": ("day_du", W(d(20), sp(), dn.KenhCha), ("hb",)),
    "S8_LOP3": ("day_du", W(d(20), sp(), lambda: dn.KhoiLopCon(sh(), 3)), ("hb",)),
    "S5": ("day_du", W(d(20), sp(5)), ("hb",)), "S12_goc": ("day_du", W(d(20), sp(12)), ()),
}
TRUNG_BINH = {"TB_3": ("day_du", ("S5", "S8", "S12_goc")), "TB_3M": ("day_du", ("S5_MEM5", "S8_MEM5", "S12_MEM5"))}
MOC = {"thuan": "C0", "day_du": "TB_3"}


def thanh_vien(ma):
    return TRUNG_BINH[ma][1] if ma in TRUNG_BINH else (ma,)


def nhanh(ma):
    return (TRUNG_BINH.get(ma) or CAU_HINH[ma])[0]


def bo_bien(X, ngay, nhom):
    them = [X]
    if "hb" in nhom:
        them = [rr.bo_bien(X, ngay, "_HB")]
    for ten, ham in (("db", lambda: dn.bien_ty_le(X)), ("lich", lambda: dn.bien_lich(DL["url"].loc[X.index])), ("td", lambda: dn.bien_tieu_de(DL["url"].loc[X.index]))):
        if ten in nhom:
            them.append(ham())
    Z = pd.concat(them, axis=1)
    return Z.drop(columns=list(dn.TROI)) if "botroi" in nhom else Z


def cac_lan(X, y, ngay, cach):
    if cach == "hang_thang":
        return [(hoc, kd) for _, hoc, kd in cac_ky(ngay, 0)]
    return rr.cac_lan(X, y, ngay, cach)


def mot_lan(viec):
    ma, cach, i, hoc, kd = viec
    X, y, ngay = DL["bien"][CAU_HINH[ma][2]], *DL["y_ngay"]
    m = CAU_HINH[ma][1]().fit(X.iloc[hoc], y.iloc[hoc], ngay.iloc[hoc])
    return pd.DataFrame({"cach": cach, "lan": i, "dong_csv": X.index[kd], "ngay": ngay.iloc[kd].to_numpy(), "y": y.iloc[kd].to_numpy(), "z": m.log_odds(X.iloc[kd])})


def chay(ds, X, y, ngay, lan, thu_muc):
    """lan: {cách chấm: [(học, chấm)]}. Lưu dự đoán từng mã ngay khi xong."""
    DL.update(y_ngay=(y, ngay), bien={n: bo_bien(X, ngay, n) for n in {CAU_HINH[m][2] for m in ds}})
    thu_muc.mkdir(parents=True, exist_ok=True)
    viec = [(ma, cach, i, hoc, kd) for ma in ds for cach, l in lan.items() for i, (hoc, kd) in enumerate(l)]
    gom = {ma: [] for ma in ds}
    with ProcessPoolExecutor(7, mp_context=get_context("fork")) as ho:
        f = {ho.submit(mot_lan, v): v[0] for v in viec}
        for k in as_completed(f):
            gom[f[k]].append(k.result())
            if len(gom[f[k]]) == len(viec) / len(ds):
                pd.concat(gom[f[k]]).sort_values(["cach", "lan", "dong_csv"]).to_csv(thu_muc / f"{f[k]}.csv", index=False)


def doc(ma, thu_muc=DU_DOAN):
    bs = [pd.read_csv(thu_muc / f"{m}.csv") for m in thanh_vien(ma)]
    return bs[0].assign(z=np.mean([b["z"] for b in bs], axis=0))


def bang():
    ra = []
    for ma in [*CAU_HINH, *TRUNG_BINH]:
        if all((DU_DOAN / f"{m}.csv").exists() for m in thanh_vien(ma)):
            r = {"nhanh": nhanh(ma), "cau_hinh": ma}
            for cach, g in doc(ma).groupby("cach"):
                cs = [chi_so(h["y"], log_p_tu_log_odds(h["z"])) for _, h in (g.groupby("lan") if cach == "5_fold" else [(0, g)])]
                r |= {f"{cach}_{k}": np.mean([x[k] for x in cs]) for k in ("log_loss", "macro_f1", "roc_auc")}
            ra.append(r)
    return pd.DataFrame(ra)


def chon(b):
    """Phương án theo quy tắc ở report/28 cho từng nhánh."""
    b, ra = b.set_index("cau_hinh"), {}
    for n, moc in MOC.items():
        c, g = b.loc[moc], b[b["nhanh"] == n]
        ok = g[(g["hang_thang_log_loss"] <= c["hang_thang_log_loss"]) & (g["5_fold_macro_f1"] >= c["5_fold_macro_f1"])]
        ra[n] = ok["5_fold_log_loss"].idxmin()
    return ra


def kiem_chung():
    """Học từ phần phát triển, chấm phần 30%: chia ngẫu nhiên, và học lại mỗi 30 ngày."""
    X, y = doc_phan("train")
    ngay, (pt, xn), c = doc_mo_ta_train()["timedelta"], rr.chia(), chon(bang())
    lan = {"ngau_nhien": [(pt, xn)], "hang_thang": [(np.intersect1d(h, pt), np.intersect1d(k, xn)) for _, h, k in cac_ky(ngay, 0)]}
    lan["hang_thang"] = [v for v in lan["hang_thang"] if len(v[1])]
    ds, tm = list(dict.fromkeys([*MOC.values(), *c.values()])), DU_DOAN / "kiem_chung"
    for l in lan.values():  # các cách chấm có số lần khác nhau nên chạy chung một lượt
        assert all(set(h) <= set(pt) and set(k) <= set(xn) for h, k in l)
    chay(list(dict.fromkeys(g for m in ds for g in thanh_vien(m))), X, y, ngay, lan, tm)
    rng, cs, kd = np.random.default_rng(2028), [], []
    for cach in lan:
        for ma in ds:
            g = doc(ma, tm).query("cach == @cach", local_dict={"cach": cach})
            cs.append({"cau_hinh": ma, "cach": cach, "so_bai": len(g)} | {k: v for k, v in chi_so(g["y"], log_p_tu_log_odds(g["z"])).items() if k in ("accuracy", "macro_f1", "roc_auc", "log_loss", "ece")})
        for n, moc in MOC.items():
            if c[n] == moc:
                continue
            a, b = (g[g["cach"] == cach] for g in (doc(moc, tm), doc(c[n], tm)))
            v = a["y"].to_numpy()
            tp = []
            for g in (a, b):
                lp = log_p_tu_log_odds(g["z"].to_numpy())
                tp.append(thanh_phan(v, g["z"].to_numpy() >= 0, lp[:, 1], lp[:, 0]))
            bt = bootstrap(tp, 9999, rng, a["ngay"] if cach == "hang_thang" else None)
            for k, (h, p) in {"log_loss": hoan_vi_trung_binh(tp[0][:, 4], tp[1][:, 4], 9999, rng), "macro_f1": hoan_vi_macro_f1(v, a["z"] >= 0, b["z"] >= 0, 9999, rng)}.items():
                duoi, tren = khoang_tin_cay(bt[1][k] - bt[0][k])
                kd.append({"nhanh": n, "a": moc, "b": c[n], "cach": cach, "chi_so": k, "hieu": h, "ktc_duoi": duoi, "ktc_tren": tren, "p": p})
    kd = pd.DataFrame(kd)
    if len(kd):
        t = kd["chi_so"] == "log_loss"
        kd.loc[t, "p_holm"] = holm(kd.loc[t, "p"])
    for ten, b in (("kiem_chung_chi_so", pd.DataFrame(cs)), ("kiem_chung_kiem_dinh", kd)):
        b = b.round({k: 6 for k in b.select_dtypes("float")})
        ghi_csv(b, THU_MUC / f"{ten}.csv")
        print(b.to_string(index=False))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--chay", nargs="*")
    p.add_argument("--kiem-chung", action="store_true")
    a = p.parse_args()
    DL.update(shares=doc_mo_ta_train()["shares"], url=doc_url_train())
    THU_MUC.mkdir(parents=True, exist_ok=True)
    if a.chay is not None:
        X, y, ngay = rr.doc_phat_trien()
        chay(a.chay or list(CAU_HINH), X, y, ngay, {c: cac_lan(X, y, ngay, c) for c in CACH_CHAM}, DU_DOAN)
    if a.kiem_chung:
        return kiem_chung()
    b = bang()
    ghi_csv(b.round({k: 6 for k in b.select_dtypes("float")}), THU_MUC / "phat_trien.csv")
    print(b.round(4).sort_values(["nhanh", "5_fold_log_loss"]).drop(columns=["6_khoi_roc_auc", "hang_thang_roc_auc"]).to_string(index=False))
    if set(MOC.values()) <= set(b["cau_hinh"]):
        print("chọn:", chon(b))


if __name__ == "__main__":
    main()
