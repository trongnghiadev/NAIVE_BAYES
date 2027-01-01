"""Vòng nghiên cứu cải tiến (report/27). Khám phá, chỉ dùng TRAIN; không đọc tập kiểm tra, T1, T2.

Train được tách một lần: 70% PHÁT TRIỂN để thử mọi ý tưởng, 30% XÁC NHẬN chỉ chấm một lần cho phương án đã chọn.
Ba cách chấm trong phần phát triển: 5 fold ngẫu nhiên; học bài cũ chấm bài mới với 6 khối và 10 khối.

Chạy: docker compose run --rm lab python src/run_research.py --chay C0 C1 ...   (ghi thêm vào nhật ký mọi cấu hình đã thử)
      docker compose run --rm lab python src/run_research.py --bang             (bảng tổng hợp)
"""

import os

os.environ.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")

import argparse
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from multiprocessing import get_context

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import StratifiedKFold, train_test_split

from calibration import log_p_tu_log_odds
from data import GOC_REPO, ghi_csv
from evaluation import chi_so, log_tu_xac_suat
from research_nb import Aode, CapBien, CapCha, DonBien, MoHinh, MoHinhTheoO, Spode, Tan, TapHop, dem_gan_day, em_ty_le, hang_gan_day, ty_le_gan_day, ty_le_nen
from preprocessing import BIEN_SO
from run_final import chia_khoi
from run_mixed_controls import TAO
from split import doc_mo_ta_train, doc_phan

THU_MUC = GOC_REPO / "results" / "nghien_cuu"
THU_MUC_DU_DOAN = GOC_REPO / "results" / "nhat_ky" / "nghien_cuu"  # không đưa lên GitHub
SEED_CHIA, TY_LE_XAC_NHAN = 2027, 0.3
CACH_CHAM = ("5_fold", "6_khoi", "10_khoi")
HANG = "_hang"


class ThuVien:
    """Bọc mô hình thư viện hoặc mô hình cũ của đề tài cho cùng giao diện fit(X, y, ngay)."""

    def __init__(self, tao):
        self.m = tao()

    def fit(self, X, y, ngay):
        self.m.fit(X, y)
        return self

    def log_odds(self, X):
        lp = self.m.log_xac_suat(X) if hasattr(self.m, "log_xac_suat") else log_tu_xac_suat(self.m.predict_proba(X)[:, 1])
        return lp[:, 1] - lp[:, 0]


def d(b=10):
    return lambda: DonBien(b)


def c(m, b=4):
    return lambda: CapBien(m, b)



def a(b):
    return lambda: Aode(b)



def sp(b=5, kappa=10.0):
    return lambda: Spode(b, kappa)



def cc(m):
    return lambda: CapCha(m)


CAU_HINH = {
    "C0": lambda: MoHinh([d()], "nhiet_do"), "C1": lambda: MoHinh([d()]),
    "M12": lambda: ThuVien(TAO["M12"]), "M13": lambda: ThuVien(TAO["M13"]),
    "GBM": lambda: ThuVien(lambda: HistGradientBoostingClassifier(learning_rate=0.05, max_iter=200, max_leaf_nodes=15, random_state=42)),
    # Vòng 1: từng ý tưởng riêng
    "K5": lambda: MoHinh([d(5)]), "K20": lambda: MoHinh([d(20)]), "K40": lambda: MoHinh([d(40)]),
    "O10": lambda: MoHinhTheoO(10), "O20": lambda: MoHinhTheoO(20),
    "P30": lambda: MoHinh([d(), c(30)]), "P100": lambda: MoHinh([d(), c(100)]),
    "TAN_T": lambda: MoHinh([Tan], "nhiet_do"), "TAN_W": lambda: MoHinh([Tan]), "AODE_T": lambda: MoHinh([Aode], "nhiet_do"),
    "TUOI180": lambda: MoHinh([d()], tau=180.0), "TUOI365": lambda: MoHinh([d()], tau=365.0),
    # Vòng 2: kết hợp. Đuôi _H: 12 biến kw và self_reference thay bằng thứ hạng so với 60 ngày trước; _HB: giữ cả hai
    "K20_P30": lambda: MoHinh([d(20), c(30)]), "K20_P100": lambda: MoHinh([d(20), c(100)]), "K20_P60_3": lambda: MoHinh([d(20), c(60, 3)]),
    "K20_P60_6": lambda: MoHinh([d(20), c(60, 6)]), "K20_TAN": lambda: MoHinh([d(20), Tan]), "K20_AODE": lambda: MoHinh([d(20), Aode]),
    "K20_H": lambda: MoHinh([d(20)]), "K20_HB": lambda: MoHinh([d(20)]), "C0_H": lambda: MoHinh([d()], "nhiet_do"),
    "K20_P60_HB": lambda: MoHinh([d(20), c(60)]), "GBM_HB": lambda: CAU_HINH["GBM"](), "GBM_H": lambda: CAU_HINH["GBM"](),
    # Vòng 3: quanh K20_AODE. A3/A8/A10: AODE với 3/8/10 khoảng; SPODE: trọng số cho từng cha; S: san số đếm giữa các khoảng
    "K20_A3": lambda: MoHinh([d(20), a(3)]), "K20_A8": lambda: MoHinh([d(20), a(8)]), "K20_A10": lambda: MoHinh([d(20), a(10)]),
    "K20_A35_A8": lambda: MoHinh([d(20), a(3), a(5), a(8)]), "K20_SPODE": lambda: MoHinh([d(20), Spode]),
    "K40S_AODE": lambda: MoHinh([lambda: DonBien(40, 1.5), Aode]), "K20_AODE_TAN": lambda: MoHinh([d(20), Aode, Tan]),
    "K20_AODE_P60": lambda: MoHinh([d(20), Aode, c(60, 6)]), "K20_AODE_HB": lambda: MoHinh([d(20), Aode]),
    "K20_AODE_P60_HB": lambda: MoHinh([d(20), Aode, c(60, 6)]), "K20_A8_P60_HB": lambda: MoHinh([d(20), a(8), c(60, 6)]),
    # Vòng 4: quanh K20_SPODE. Số sau S là số khoảng của SPODE; k30, k100 là số bài giả làm trơn
    "S5": lambda: MoHinh([sp()]), "K20_S3": lambda: MoHinh([d(20), sp(3)]), "K20_S8": lambda: MoHinh([d(20), sp(8)]),
    "K20_S12": lambda: MoHinh([d(20), sp(12)]), "K20_S8_k30": lambda: MoHinh([d(20), sp(8, 30.0)]), "K20_S8_k100": lambda: MoHinh([d(20), sp(8, 100.0)]),
    "K20_S3_S8": lambda: MoHinh([d(20), sp(3), sp(8)]), "K20_S5_TAN": lambda: MoHinh([d(20), sp(), Tan]), "K20_S5_P60": lambda: MoHinh([d(20), sp(), c(60, 6)]),
    "K20_S5_HB": lambda: MoHinh([d(20), sp()]), "K20_S8_HB": lambda: MoHinh([d(20), sp(8)]), "K20_S5_TUOI365": lambda: MoHinh([d(20), sp()], tau=365.0),
    # Vòng 5
    "K20_S12_HB": lambda: MoHinh([d(20), sp(12)]), "K20_S5_S12_HB": lambda: MoHinh([d(20), sp(5), sp(12)]), "K40_S8_HB": lambda: MoHinh([d(40), sp(8)]),
    "K20_S8_A8_HB": lambda: MoHinh([d(20), sp(8), a(8)]), "K20_S8_TUOI720_HB": lambda: MoHinh([d(20), sp(8)], tau=720.0),
    # Vòng 6: trung bình nhiều mô hình, mỗi mô hình dùng một phần biến chọn ngẫu nhiên
    "RS12": lambda: TapHop(12), "RS12_HB": lambda: TapHop(12), "RS12_40_HB": lambda: TapHop(12, 0.4), "RS12_80_HB": lambda: TapHop(12, 0.8),
    # Vòng 7. Đuôi _HA: thứ hạng của mọi biến số; _HD: _HB cộng mật độ bài đăng 7 ngày trước
    "K20_S8_HA": lambda: MoHinh([d(20), sp(8)]), "K20_S8_HD": lambda: MoHinh([d(20), sp(8)]), "GBM_HD": lambda: CAU_HINH["GBM"](),
    "RS24_80_HB": lambda: TapHop(24, 0.8), "RS12_80_HD": lambda: TapHop(12, 0.8),
    # Vòng 8: cặp biến làm cha
    "K20_C30_HB": lambda: MoHinh([d(20), cc(30)]), "K20_S8_C30_HB": lambda: MoHinh([d(20), sp(8), cc(30)]), "K20_S8_C60_HB": lambda: MoHinh([d(20), sp(8), cc(60)]),
}
# Trung bình log-odds của nhiều mô hình đã chạy; TB_GBM không thuộc họ Naive Bayes, chỉ để tham khảo
TRUNG_BINH = {"TB_S5S8": ("K20_S5_HB", "K20_S8_HB"), "TB_3": ("K20_S5_HB", "K20_S8_HB", "K20_S12"), "TB_TUOI": ("K20_S8_HB", "K20_S12", "K20_S5_TUOI365"),
              "TB_A8": ("K20_S8_HB", "K20_A8_P60_HB"), "TB_HB3": ("K20_S5_HB", "K20_S8_HB", "K20_S12_HB"), "TB_5": ("K20_S5_HB", "K20_S8_HB", "K20_S12", "K20_A8_P60_HB", "K20_S5_TUOI365"),
              "TB_RSC": ("RS12_80_HB", "K20_S8_C30_HB"), "TB_RS": ("RS12", "RS12_HB"), "TB_RS3": ("RS12_HB", "K20_S8_HB", "K20_S12"), "TB_GBM": ("K20_S8_HB", "GBM_HB")}

VONG_1 = tuple(CAU_HINH)[:tuple(CAU_HINH).index("K20_P30")]  # EM hỏng ở mọi cấu hình vòng 1 nên không thử tiếp


def chia():
    """(chỉ số vị trí của phần phát triển, của phần xác nhận) trên doc_phan("train"); cố định theo SEED_CHIA."""
    _, y = doc_phan("train")
    pt, xn = train_test_split(np.arange(len(y)), test_size=TY_LE_XAC_NHAN, stratify=y, random_state=SEED_CHIA)
    return np.sort(pt), np.sort(xn)


def bo_bien(X, ngay, ma):
    """Bảng đặc trưng theo đuôi của mã cấu hình. Thứ hạng chỉ nhìn bài đăng trước, không dùng nhãn."""
    duoi = ma.rsplit("_", 1)[-1]
    if duoi not in ("H", "HB", "HA", "HD"):
        return X
    cot = [v for v in X if v.startswith(("kw_", "self_reference_")) or (duoi == "HA" and v in BIEN_SO)]
    H = pd.DataFrame(hang_gan_day(X, ngay, cot), X.index, [v + HANG for v in cot])
    if duoi == "HD":  # thêm mật độ bài đăng 7 ngày trước: mọi bài, và bài cùng kênh
        kenh = X[[v for v in X if v.startswith("data_channel_is_")]].to_numpy() @ np.arange(1, 7)
        H[["so_bai" + HANG, "so_bai_cung_kenh" + HANG]] = dem_gan_day(ngay, kenh)
    return pd.concat([X.drop(columns=cot) if duoi == "H" else X, H], axis=1)


def doc_phat_trien():
    X, y = doc_phan("train")
    pt, _ = chia()
    return X.iloc[pt], y.iloc[pt], doc_mo_ta_train()["timedelta"].iloc[pt]


def cac_lan(X, y, ngay, cach):
    """[(vị trí học, vị trí chấm)] của một cách chấm."""
    if cach == "5_fold":
        return list(StratifiedKFold(5, shuffle=True, random_state=SEED_CHIA).split(X, y))
    n = int(cach.split("_")[0])
    k = chia_khoi(ngay, n)
    return [(np.flatnonzero(k < j), np.flatnonzero(k == j)) for j in range(1, n)]


DL = {}


def mot_lan(viec):
    ma, cach, i = viec
    X, y, ngay = DL["du_lieu"]
    hoc, kd = cac_lan(X, y, ngay, cach)[i]
    t = time.perf_counter()
    X = DL["bo_bien"][ma]
    m = CAU_HINH[ma]().fit(X.iloc[hoc], y.iloc[hoc], ngay.iloc[hoc])
    z = m.log_odds(X.iloc[kd])
    return pd.DataFrame({"cach": cach, "lan": i + 1, "dong_csv": X.index[kd], "ngay": ngay.iloc[kd].to_numpy(), "y": y.iloc[kd].to_numpy(),
                         "z": z, "pi_hoc": y.iloc[hoc].mean(), "lam": getattr(m, "lam_", np.nan), "giay": time.perf_counter() - t})


def chay(ds, so_tien_trinh=7):
    DL["du_lieu"] = X, y, ngay = doc_phat_trien()
    DL["bo_bien"] = {ma: bo_bien(X, ngay, ma) for ma in ds}
    THU_MUC_DU_DOAN.mkdir(parents=True, exist_ok=True)
    viec = [(ma, cach, i) for ma in ds for cach in CACH_CHAM for i in range(len(cac_lan(X, y, ngay, cach)))]
    gom = {ma: [] for ma in ds}
    with ProcessPoolExecutor(so_tien_trinh, mp_context=get_context("fork")) as ho:
        f = {ho.submit(mot_lan, v): v for v in viec}
        for k in as_completed(f):
            ma = f[k][0]
            gom[ma].append(k.result())
            if len(gom[ma]) == len(viec) / len(ds):  # xong cấu hình nào lưu ngay cấu hình đó
                pd.concat(gom[ma]).sort_values(["cach", "lan"], kind="stable").to_csv(THU_MUC_DU_DOAN / f"{ma}.csv", index=False)
                print("xong", ma, flush=True)


def doc_du_doan(ma):
    """Dự đoán đã lưu. Đuôi +EM: dời z của từng lô chấm theo tỷ lệ lớp do EM ước lượng, không dùng nhãn; +N50: tỷ lệ nền 50%; +G60: tỷ lệ Popular của các bài học trong 60 ngày trước."""
    ten = ma.split("+")[0]
    bs = [pd.read_csv(THU_MUC_DU_DOAN / f"{m}.csv").sort_values(["cach", "lan", "dong_csv"], ignore_index=True) for m in TRUNG_BINH.get(ten, (ten,))]
    b = bs[0].assign(z=np.mean([x["z"] for x in bs], axis=0))
    if ma.endswith("+N50"):
        b["z"] = ty_le_nen(b["z"], b["pi_hoc"])
    if ma.endswith("+G60"):
        if "du_lieu" not in DL:
            DL["du_lieu"] = doc_phat_trien()
        X, y, ngay = DL["du_lieu"]
        for (cach, lan), g in b.groupby(["cach", "lan"]):
            hoc, _ = cac_lan(X, y, ngay, cach)[lan - 1]
            b.loc[g.index, "z"] = ty_le_nen(g["z"], g["pi_hoc"], ty_le_gan_day(g["ngay"], ngay.iloc[hoc], y.iloc[hoc]))
    if ma.endswith("+EM"):
        b["z"] = b.groupby(["cach", "lan"])["z"].transform(lambda z: em_ty_le(z.to_numpy(), b.loc[z.index[0], "pi_hoc"])[0])
    return b


def tom_tat(ma):
    """5 fold: trung bình các fold. Theo thời gian: chỉ số gộp mọi bài được chấm."""
    b, ra = doc_du_doan(ma), {"cau_hinh": ma}
    for cach, g in b.groupby("cach"):
        cs = [chi_so(h["y"], log_p_tu_log_odds(h["z"])) for _, h in (g.groupby("lan") if cach == "5_fold" else [(0, g)])]
        ra |= {f"{cach}_{k}": np.mean([x[k] for x in cs]) for k in ("macro_f1", "roc_auc", "log_loss")}
    return ra | {"giay": b.groupby(["cach", "lan"])["giay"].first().sum()}


def bang():
    ds = [p.stem for p in sorted(THU_MUC_DU_DOAN.glob("*.csv"))]
    ds = [m for m in CAU_HINH if m in ds] + [m for m, v in TRUNG_BINH.items() if set(v) <= set(ds)]
    return pd.DataFrame([tom_tat(m + e) for m in ds for e in ("", "+N50", "+G60", *(["+EM"] if m in VONG_1 else []))])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--chay", nargs="+", choices=list(CAU_HINH))
    p.add_argument("--bang", action="store_true")
    a = p.parse_args()
    if a.chay:
        chay(a.chay)
    b = bang()
    THU_MUC.mkdir(parents=True, exist_ok=True)
    ghi_csv(b.drop(columns="giay").round(6), THU_MUC / "phat_trien.csv")
    print(b.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
