"""Vòng nghiên cứu về dữ liệu và Naive Bayes thuần (report/28). Khám phá, chỉ dùng TRAIN.

Chạy: docker compose run --rm lab python src/run_research_data.py --chay [mã ...]   (không nêu mã: mọi cấu hình)
      docker compose run --rm lab python src/run_research_data.py --phan-tich        (sau --chay)
      docker compose run --rm lab python src/run_research_data.py --kiem-chung       (30% để riêng, đã mở một lần ở report/27)
Sinh: results/nghien_cuu_du_lieu/
"""

import run_research as rr
from run_ablation import bien_nghi_ngo  # đặt số luồng trước khi nạp NumPy

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from multiprocessing import get_context

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

import data_nb as dn
import local_nb as ln
from calibration import log_p_tu_log_odds
from data import GOC_REPO, ghi_csv
from evaluation import chi_so
from hypothesis_tests import bootstrap, hoan_vi_macro_f1, hoan_vi_trung_binh, holm, khoang_tin_cay, thanh_phan
from research_nb import Aode, CapBien, DonBien, MoHinh, Spode
from run_research_monthly import cac_ky
from split import doc_mo_ta_train, doc_phan, doc_url_train

THU_MUC = GOC_REPO / "results" / "nghien_cuu_du_lieu"
DU_DOAN = GOC_REPO / "results" / "nhat_ky" / "nghien_cuu_du_lieu"
CACH_CHAM = ("5_fold", "6_khoi", "hang_thang")
DL = {}


def sh():
    return DL["shares"]


def d(b=10, lan=0.0):
    return lambda: DonBien(b, lan)


def sp(b=8):
    return lambda: Spode(b)


def nhan(tao, kieu, h):
    return lambda: dn.NhanKhac(tao, sh(), kieu, h)


def T(*khoi):
    return lambda: MoHinh(list(khoi), "nhiet_do")


def W(*khoi):
    return lambda: MoHinh(list(khoi))


def gh(m, b=5, trung_lap=False):
    return lambda: dn.BienGhep(m, b, trung_lap)


def hx():
    return lambda: ln.HangXom(sh())


def gt(kappa):
    return lambda: ln.GiaTri(kappa)


def G(*khoi, phan_hoach=False):
    return lambda: dn.NBChonBien(nhan(lambda: dn.Kho(*khoi), "bo", 0.35), phan_hoach)


def TS(*khoi):
    return lambda: dn.NBTanSuat(nhan(lambda: dn.Kho(*khoi), "bo", 0.35))


def GP(*khoi):
    return G(*khoi, phan_hoach=True)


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
    # report/29: ghép biến; mọi bản có biến lịch và bỏ bài sát ngưỡng khi đếm
    "G_K": ("ghep", G(d(5), d(10), d(20), d(40)), ("lich",)), "G_J40": ("ghep", G(d(20), gh(40)), ("lich",)), "G_J100": ("ghep", G(d(20), gh(100)), ("lich",)),
    "G_JT": ("ghep", G(d(20), gh(40), gh(40, 5, True)), ("lich",)), "G_J8": ("ghep", G(d(20), gh(40, 8)), ("lich",)),
    "G_JH": ("ghep", G(d(20), gh(100)), ("hb", "db", "lich")), "G_KJ": ("ghep", G(d(5), d(10), d(20), d(40), gh(100)), ("lich",)),
    "GP_K": ("ghep", GP(d(5), d(10), d(20), d(40)), ("lich",)), "GP_J40": ("ghep", GP(d(20), gh(40)), ("lich",)), "GP_J100": ("ghep", GP(d(20), gh(100)), ("lich",)),
    "GP_JT": ("ghep", GP(d(20), gh(40), gh(40, 5, True)), ("lich",)), "GP_KJ": ("ghep", GP(d(5), d(10), d(20), d(40), gh(100)), ("lich",)),
    "C0_BN": ("bo_nghi_ngo", lambda: CAU_HINH["C0"][1](), ("bonghi",)), "SEL20_BN": ("bo_nghi_ngo", lambda: dn.NBChonBien(nhan(d(20), "bo", 0.35)), ("lich", "bonghi")),
    "S8_BN": ("bo_nghi_ngo", W(d(20), sp()), ("bonghi",)),
    # report/30: vùng gần ngưỡng
    "NN3": ("vung", lambda: dn.NBNhieuNguong(d(20), sh(), (1000, 1400, 2000)), ("lich",)), "NN5": ("vung", lambda: dn.NBNhieuNguong(d(20), sh(), (700, 1000, 1400, 2000, 4000)), ("lich",)),
    "VUNG_NB": ("chan_doan", lambda: dn.ChiVung(lambda: dn.NBChonBien(d(20)), sh()), ("lich",)), "VUNG_GBM": ("chan_doan", lambda: dn.ChiVung(rr.CAU_HINH["GBM"], sh()), ("lich",)),
    "GBM_L": ("chan_doan", lambda: rr.CAU_HINH["GBM"](), ("lich",)),
    "CHUNG_VUNG": ("vung", lambda: dn.ChungVaVung(CAU_HINH["SEL20_LICH_BO"][1], CAU_HINH["VUNG_NB"][1]), ("lich",)),
    # report/31: làm mượt, hàng xóm, Naive Bayes địa phương
    "MUOT40": ("moi", lambda: dn.NBChonBien(nhan(d(40, 1.5), "bo", 0.35)), ("lich",)), "MUOT100": ("moi", lambda: dn.NBChonBien(nhan(d(100, 3.0), "bo", 0.35)), ("lich",)),
    "HX": ("moi", G(d(20), lambda: ln.HangXom(sh())), ("lich",)), "HX_MUOT": ("moi", G(d(40, 1.5), lambda: ln.HangXom(sh())), ("lich",)),
    "DP500": ("moi", lambda: ln.NBDiaPhuong(CAU_HINH["SEL20_LICH_BO"][1], 500), ("lich",)), "DP2000": ("moi", lambda: ln.NBDiaPhuong(CAU_HINH["SEL20_LICH_BO"][1], 2000), ("lich",)),
    "DP2000_C": ("moi", lambda: ln.NBDiaPhuong(CAU_HINH["SEL20_LICH_BO"][1], 2000, True), ("lich",)),
    "GT10": ("moi", G(d(20), gt(10)), ("lich",)), "GT30": ("moi", G(d(20), gt(30)), ("lich",)), "GT_HX": ("moi", G(d(20), gt(10), lambda: ln.HangXom(sh())), ("lich",)),
    "GT_HX_DP": ("moi", lambda: ln.TongHop(CAU_HINH["GT_HX"][1], CAU_HINH["DP2000"][1]), ("lich",)),
    "S8_GT": ("day_du", W(d(20), sp(), gt(10)), ("hb",)), "TS_GT_HX": ("moi", TS(d(20), gt(10), lambda: ln.HangXom(sh())), ("lich",)),
    "S5_HX": ("day_du", W(d(20), sp(5), hx()), ("hb",)), "S8_HX": ("day_du", W(d(20), sp(8), hx()), ("hb",)), "S12_HX": ("day_du", W(d(20), sp(12), hx()), ()),
    "TS_HX": ("moi", TS(d(20), hx()), ("lich",)), "TS_HX_HB": ("moi", TS(d(20), hx()), ("hb", "lich")), "TS_J40_HX": ("moi", TS(d(20), gh(40), hx()), ("lich",)),
    "TS": ("ghep", TS(d(20)), ("lich",)), "TS_J40": ("ghep", TS(d(20), gh(40)), ("lich",)), "TS_HB": ("ghep", TS(d(20)), ("hb", "lich")),
    "S8_P60": ("day_du", lambda: MoHinh([d(20), sp(), lambda: CapBien(60, 6)], co_dinh_cap=True), ("hb",)), "K20_P60": ("day_du", lambda: MoHinh([d(20), lambda: CapBien(60, 6)], co_dinh_cap=True), ("hb",)),
    "S8": ("day_du", W(d(20), sp()), ("hb",)), "S8_DB": ("day_du", W(d(20), sp()), ("hb", "db")), "S8_LICH": ("day_du", W(d(20), sp()), ("hb", "lich")),
    "S8_TD": ("day_du", W(d(20), sp()), ("hb", "td")), "S8_MEM5": ("day_du", W(nhan(d(20), "mem", 0.5), nhan(sp(), "mem", 0.5)), ("hb",)),
    "S8_BO35": ("day_du", W(nhan(d(20), "bo", 0.35), nhan(sp(), "bo", 0.35)), ("hb",)), "S8_KENH": ("day_du", W(d(20), sp(), dn.KenhCha), ("hb",)),
    "S8_LOP3": ("day_du", W(d(20), sp(), lambda: dn.KhoiLopCon(sh(), 3)), ("hb",)),
    "S5": ("day_du", W(d(20), sp(5)), ("hb",)), "S12_goc": ("day_du", W(d(20), sp(12)), ()),
}
TRUNG_BINH = {"TB_3": ("day_du", ("S5", "S8", "S12_goc")), "TB_3M": ("day_du", ("S5_MEM5", "S8_MEM5", "S12_MEM5")),
              "TB_NB": ("moi", ("TS_GT_HX", "DP2000_C", "HX")), "TB_NB2": ("moi", ("TS_J40_HX", "DP2000_C", "TS_GT_HX")),
              "TB_HX": ("day_du", ("S5_HX", "S8_HX", "S12_HX")), "TB_HX_DP": ("day_du", ("S5_HX", "S8_HX", "S12_HX", "DP2000_C")), "TB_DP": ("day_du", ("S5", "S8", "S12_goc", "DP2000_C"))}
MOC = {"thuan": "C0", "day_du": "TB_3", "ghep": "SEL20_LICH_BO", "vung": "SEL20_LICH_BO", "moi": "SEL20_LICH_BO"}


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
    if "bonghi" in nhom:
        Z = Z.drop(columns=bien_nghi_ngo(X))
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
        if moc not in b.index or n not in set(b["nhanh"]):
            continue
        c, g = b.loc[moc], b[(b["nhanh"] == n) | (b.index == moc)]
        ok = g[(g["hang_thang_log_loss"] <= c["hang_thang_log_loss"]) & (g["5_fold_macro_f1"] >= c["5_fold_macro_f1"])]
        ra[n] = ok["5_fold_log_loss"].idxmin()
    return ra


def kiem_chung(cac_nhanh=("thuan", "day_du")):
    """Học từ phần phát triển, chấm phần 30%: chia ngẫu nhiên, và học lại mỗi 30 ngày."""
    X, y = doc_phan("train")
    ngay, (pt, xn), c = doc_mo_ta_train()["timedelta"], rr.chia(), {n: m for n, m in chon(bang()).items() if n in cac_nhanh}
    lan = {"ngau_nhien": [(pt, xn)], "hang_thang": [(np.intersect1d(h, pt), np.intersect1d(k, xn)) for _, h, k in cac_ky(ngay, 0)]}
    lan["hang_thang"] = [v for v in lan["hang_thang"] if len(v[1])]
    ds, tm = list(dict.fromkeys([*(MOC[n] for n in c), *c.values()])), DU_DOAN / "kiem_chung"
    for l in lan.values():  # các cách chấm có số lần khác nhau nên chạy chung một lượt
        assert all(set(h) <= set(pt) and set(k) <= set(xn) for h, k in l)
    chay(list(dict.fromkeys(g for m in ds for g in thanh_vien(m))), X, y, ngay, lan, tm)
    rng, cs, kd = np.random.default_rng(2028), [], []
    for cach in lan:
        for ma in ds:
            g = doc(ma, tm)
            g = g[g["cach"] == cach]
            cs.append({"cau_hinh": ma, "cach": cach, "so_bai": len(g)} | {k: v for k, v in chi_so(g["y"], log_p_tu_log_odds(g["z"])).items() if k in ("accuracy", "macro_f1", "roc_auc", "log_loss", "ece")})
        for n in c:
            moc = MOC[n]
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
        ghi_csv(b, THU_MUC / (f"{ten}.csv" if "thuan" in cac_nhanh else f"{ten}_{'_'.join(cac_nhanh)}.csv"))
        print(b.to_string(index=False))


def chia_lai(ds=("C0", "SEL20_BO", "SEL20_LICH_BO"), hat_giong=(1, 2, 3, 4, 5)):
    """Chia lại 70/30 toàn bộ tập huấn luyện với các hạt giống khác; bài trùng với phần phát triển nên không phải bằng chứng độc lập."""
    X, y = doc_phan("train")
    lan = {f"hat_giong_{s}": [train_test_split(np.arange(len(y)), test_size=rr.TY_LE_XAC_NHAN, stratify=y, random_state=s)] for s in hat_giong}
    chay(list(ds), X, y, doc_mo_ta_train()["timedelta"], lan, DU_DOAN / "chia_lai")
    b = pd.DataFrame([{"hat_giong": c.rsplit("_", 1)[1], "cau_hinh": m} | {k: v for k, v in chi_so(g["y"], log_p_tu_log_odds(g["z"])).items() if k in ("macro_f1", "roc_auc", "log_loss")}
                      for m in ds for c, g in doc(m, DU_DOAN / "chia_lai").groupby("cach")])
    ghi_csv(b.round(6), THU_MUC / "chia_lai.csv")
    print(b.round(4).to_string(index=False))


class CuaSo:
    """Chỉ học các bài đăng trong so_ngay ngày gần nhất của phần học."""

    def __init__(self, tao, so_ngay):
        self.tao, self.so_ngay = tao, so_ngay

    def fit(self, X, y, ngay):
        t = (ngay - ngay.min() < self.so_ngay).to_numpy()
        self.m = self.tao().fit(X[t], y[t], ngay[t])
        return self

    def log_odds(self, X):
        return self.m.log_odds(X)


def luong_du_lieu(ty_le=(0.05, 0.1, 0.2, 0.4, 0.7, 1.0), cac_lan=3, ds=("C0", "SEL20_LICH_BO", "S8"), cua_so=(180, 365)):
    """Đường học (phần con ngẫu nhiên lồng nhau của phần phát triển), và học lại mỗi 30 ngày chỉ với bài gần đây."""
    X, y = doc_phan("train")
    ngay, (pt, xn), lan = doc_mo_ta_train()["timedelta"], rr.chia(), {}
    for r in range(cac_lan):
        hv = np.random.default_rng(r).permutation(pt)
        for q in ty_le:
            lan[f"{q}|{r}"] = [(np.sort(hv[:round(q * len(pt))]), xn)]
    tm = DU_DOAN / "duong_hoc"
    chay(list(ds), X, y, ngay, lan, tm)
    b = pd.DataFrame([{"cau_hinh": m, "ty_le": float(c.split("|")[0]), "so_bai_hoc": round(float(c.split("|")[0]) * len(pt)), "lan": int(c.split("|")[1])}
                      | {k: v for k, v in chi_so(g["y"], log_p_tu_log_odds(g["z"])).items() if k in ("macro_f1", "log_loss")} for m in ds for c, g in doc(m, tm).groupby("cach")])
    b = b.groupby(["cau_hinh", "ty_le", "so_bai_hoc"])[["macro_f1", "log_loss"]].mean().reset_index()
    ghi_csv(b.round(6), THU_MUC / "duong_hoc.csv")
    print(b.round(4).to_string(index=False))
    ra, goc = [], CAU_HINH["SEL20_LICH_BO"]
    for n in cua_so:
        CAU_HINH[f"CUA{n}"] = ("cua_so", lambda n=n: CuaSo(goc[1], n), goc[2])
    Xp, yp, np_ = rr.doc_phat_trien()
    ds = ["SEL20_LICH_BO", *(f"CUA{n}" for n in cua_so)]
    chay(ds, Xp, yp, np_, {"hang_thang": cac_lan_cu(np_)}, DU_DOAN / "cua_so")
    for m in ds:
        g = doc(m, DU_DOAN / "cua_so")
        ra.append({"cau_hinh": m} | {k: v for k, v in chi_so(g["y"], log_p_tu_log_odds(g["z"])).items() if k in ("macro_f1", "roc_auc", "log_loss")})
    b = pd.DataFrame(ra)
    ghi_csv(b.round(6), THU_MUC / "cua_so.csv")
    print(b.round(4).to_string(index=False))


def do_tre(ds=("C0", "SEL20_LICH_BO", "TB_3"), tre=(0, 30, 60, 90, 150, 240)):
    """Chấm cùng một nhóm bài nhưng học đến trước đó tre ngày."""
    X, y, ngay = rr.doc_phat_trien()
    tm = DU_DOAN / "do_tre"
    chay([g for m in ds for g in thanh_vien(m)], X, y, ngay, {str(t): [(h, k) for i, h, k in cac_ky(ngay, t) if i >= 14] for t in tre}, tm)
    b = pd.DataFrame([{"cau_hinh": m, "tre": int(c), "so_bai": len(g)} | {k: v for k, v in chi_so(g["y"], log_p_tu_log_odds(g["z"])).items() if k in ("macro_f1", "roc_auc", "log_loss")}
                      for m in ds for c, g in doc(m, tm).groupby("cach")]).sort_values(["cau_hinh", "tre"])
    ghi_csv(b.round(6), THU_MUC / "do_tre.csv")
    print(b.round(4).to_string(index=False))


def cac_lan_cu(ngay, tu_ky=14):
    """Các kỳ 30 ngày đủ muộn để cửa sổ 365 ngày khác với học mọi bài."""
    return [(h, k) for i, h, k in cac_ky(ngay, 0) if i >= tu_ky]


def bien_duoc_chon(ma="SEL20_LICH_BO"):
    """Thứ tự chọn khi học toàn bộ phần phát triển, và số fold (trong 5) cũng chọn biến đó."""
    X, y, ngay = rr.doc_phat_trien()
    Z = bo_bien(X, ngay, CAU_HINH[ma][2])
    hoc = lambda i: CAU_HINH[ma][1]().fit(Z.iloc[i], y.iloc[i], ngay.iloc[i])  # noqa: E731
    m, fold = hoc(np.arange(len(y))), [hoc(h) for h, _ in rr.cac_lan(X, y, ngay, "5_fold")]
    dem = np.bincount(np.concatenate([f.chon_ for f in fold]), minlength=Z.shape[1])
    b = pd.DataFrame({"buoc": range(1, len(m.chon_) + 1), "bien": Z.columns[m.chon_], "log_loss": m.duong_, "so_fold_cung_chon": dem[m.chon_]})
    ghi_csv(b.round(6), THU_MUC / "bien_duoc_chon.csv")
    print(b.round(4).to_string(index=False), "\nsố biến mỗi fold:", [len(f.chon_) for f in fold], "T:", round(m.T_, 3))
    return b


def do_kho_theo_shares():
    """Tỷ lệ đoán đúng trên 5 fold theo số lượt chia sẻ thật của bài."""
    moc, ra = [0, 700, 1000, 1200, 1400, 2000, 3000, 5000, 10000, np.inf], []
    for ma in ("C0", "SEL20_LICH_BO", "TB_3"):
        b = doc(ma)
        b = b[b["cach"] == "5_fold"]
        g = pd.cut(sh().loc[b["dong_csv"]].to_numpy(), moc, right=False)
        ra += [{"cau_hinh": ma, "tu": int(k.left), "den": k.right, "so_bai": len(v), "ty_le_dung": ((v["z"] >= 0) == v["y"]).mean()} for k, v in b.groupby(g, observed=True)]
    b = pd.DataFrame(ra)
    ghi_csv(b.round(6), THU_MUC / "do_kho_theo_shares.csv")
    return b


def ve(bien, kho):
    from eda import CHU, MAU, plt, so_vn
    hinh, (a, b) = plt.subplots(1, 2, figsize=(9.5, 3.6), layout="constrained")
    for ma, mau, dau, ten in (("C0", MAU[0], "o", "C0: mô hình cuối"), ("SEL20_LICH_BO", MAU[1], "s", "Naive Bayes chọn biến"), ("TB_3", "#808080", "^", "TB3")):
        v = kho[kho["cau_hinh"] == ma]
        a.plot(range(len(v)), 100 * v["ty_le_dung"], "-", marker=dau, color=mau, markersize=5, label=ten)
    f = lambda x: f"{x:,}".replace(",", ".")  # noqa: E731
    a.set_xticks(range(len(v)), [f"≥ {f(t)}" for t in v["tu"]], rotation=45, ha="right")
    a.set(xlabel="Số lượt chia sẻ thật (cận dưới của nhóm)", ylabel="Đoán đúng (%)", title="Bài gần ngưỡng 1.400 rất khó đoán")
    a.axvline(3.5, color="#808080", linestyle="--", linewidth=0.9)
    a.legend(frameon=False, labelcolor=CHU)
    a.grid(axis="y")
    b.plot(bien["buoc"], bien["log_loss"], "-", color=MAU[1], marker="o", markersize=4)
    b.set(xlabel="Số biến đã chọn", ylabel="Log Loss ngoài fold", title="Chọn biến từng bước")
    b.yaxis.set_major_formatter(lambda v, _: so_vn(v, 2))
    b.grid(axis="y")
    hinh.savefig(THU_MUC / "du_lieu_va_nb.png", dpi=200)


def ve_duong_hoc():
    from eda import CHU, MAU, plt, so_vn
    b = pd.read_csv(THU_MUC / "duong_hoc.csv")
    hinh, truc = plt.subplots(1, 2, figsize=(9.5, 3.4), layout="constrained")
    for a, cot, ten in zip(truc, ("log_loss", "macro_f1"), ("Log Loss (thấp là tốt)", "Macro-F1 (cao là tốt)")):
        for ma, mau, dau, nhan_ in (("C0", MAU[0], "o", "C0: mô hình cuối"), ("SEL20_LICH_BO", MAU[1], "s", "Naive Bayes chọn biến"), ("S8", "#808080", "^", "Có trọng số và phụ thuộc một cha")):
            v = b[b["cau_hinh"] == ma]
            a.plot(v["so_bai_hoc"], v[cot], "-", marker=dau, color=mau, markersize=5, label=nhan_)
        a.set_xscale("log")
        a.set_xticks(v["so_bai_hoc"], ["" if q == 0.7 else f"{n:,}".replace(",", ".") for n, q in zip(v["so_bai_hoc"], v["ty_le"])])
        a.minorticks_off()
        a.yaxis.set_major_formatter(lambda x, _: so_vn(x, 2))
        a.set(xlabel="Số bài để học (thang log)", title=ten)
        a.grid(axis="y")
    truc[0].legend(frameon=False, labelcolor=CHU)
    hinh.savefig(THU_MUC / "duong_hoc.png", dpi=200)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--chay", nargs="*")
    p.add_argument("--kiem-chung", nargs="*", choices=list(MOC))
    p.add_argument("--phan-tich", action="store_true", help="biến được chọn, độ khó theo shares và hình")
    p.add_argument("--chia-lai", action="store_true", help="năm lần chia 70/30 khác")
    p.add_argument("--luong-du-lieu", action="store_true", help="đường học và cửa sổ thời gian")
    p.add_argument("--do-tre", action="store_true", help="học đến trước đó 0-240 ngày")
    p.add_argument("--ve-duong-hoc", action="store_true")
    a = p.parse_args()
    if a.ve_duong_hoc:
        return ve_duong_hoc()
    DL.update(shares=doc_mo_ta_train()["shares"], url=doc_url_train())
    THU_MUC.mkdir(parents=True, exist_ok=True)
    if a.chay is not None:
        X, y, ngay = rr.doc_phat_trien()
        chay(a.chay or list(CAU_HINH), X, y, ngay, {c: cac_lan(X, y, ngay, c) for c in CACH_CHAM}, DU_DOAN)
    if a.kiem_chung is not None:
        return kiem_chung(*([tuple(a.kiem_chung)] if a.kiem_chung else []))
    if a.luong_du_lieu:
        return luong_du_lieu()
    if a.do_tre:
        return do_tre()
    if a.chia_lai:
        return chia_lai()
    if a.phan_tich:
        return ve(bien_duoc_chon(), do_kho_theo_shares())
    b = bang()
    ghi_csv(b.round({k: 6 for k in b.select_dtypes("float")}), THU_MUC / "phat_trien.csv")
    print(b.round(4).sort_values(["nhanh", "5_fold_log_loss"]).drop(columns=["6_khoi_roc_auc", "hang_thang_roc_auc"]).to_string(index=False))
    if set(MOC.values()) <= set(b["cau_hinh"]):
        print("chọn:", chon(b))


if __name__ == "__main__":
    main()
