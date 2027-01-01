"""Vòng nghiên cứu cải tiến (report/27). Khám phá, chỉ dùng TRAIN; không đọc tập kiểm tra, T1, T2.

Train được tách một lần: 70% PHÁT TRIỂN để thử mọi ý tưởng, 30% XÁC NHẬN chỉ chấm một lần cho phương án đã chọn.
Ba cách chấm trong phần phát triển: 5 fold ngẫu nhiên; học bài cũ chấm bài mới với 6 khối và 10 khối.

Chạy: docker compose run --rm lab python src/run_research.py --chay C0 C1 ...   (ghi thêm vào nhật ký mọi cấu hình đã thử)
      docker compose run --rm lab python src/run_research.py --bang             (bảng tổng hợp)
"""

import os

os.environ.update(OMP_NUM_THREADS="2", OPENBLAS_NUM_THREADS="2")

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
from research_nb import Aode, CapBien, DonBien, MoHinh, MoHinhTheoO, Tan, em_ty_le
from run_final import chia_khoi
from run_mixed_controls import TAO
from split import doc_mo_ta_train, doc_phan

THU_MUC = GOC_REPO / "results" / "nghien_cuu"
THU_MUC_DU_DOAN = GOC_REPO / "results" / "nhat_ky" / "nghien_cuu"  # không đưa lên GitHub
SEED_CHIA, TY_LE_XAC_NHAN = 2027, 0.3
CACH_CHAM = ("5_fold", "6_khoi", "10_khoi")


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
}


def chia():
    """(chỉ số vị trí của phần phát triển, của phần xác nhận) trên doc_phan("train"); cố định theo SEED_CHIA."""
    _, y = doc_phan("train")
    pt, xn = train_test_split(np.arange(len(y)), test_size=TY_LE_XAC_NHAN, stratify=y, random_state=SEED_CHIA)
    return np.sort(pt), np.sort(xn)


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
    m = CAU_HINH[ma]().fit(X.iloc[hoc], y.iloc[hoc], ngay.iloc[hoc])
    z = m.log_odds(X.iloc[kd])
    return pd.DataFrame({"cach": cach, "lan": i + 1, "dong_csv": X.index[kd], "ngay": ngay.iloc[kd].to_numpy(), "y": y.iloc[kd].to_numpy(),
                         "z": z, "pi_hoc": y.iloc[hoc].mean(), "lam": getattr(m, "lam_", np.nan), "giay": time.perf_counter() - t})


def chay(ds, so_tien_trinh=4):
    DL["du_lieu"] = X, y, ngay = doc_phat_trien()
    THU_MUC_DU_DOAN.mkdir(parents=True, exist_ok=True)
    viec = [(ma, cach, i) for ma in ds for cach in CACH_CHAM for i in range(len(cac_lan(X, y, ngay, cach)))]
    gom = {ma: [] for ma in ds}
    with ProcessPoolExecutor(so_tien_trinh, mp_context=get_context("fork")) as ho:
        f = {ho.submit(mot_lan, v): v for v in viec}
        for k in as_completed(f):
            gom[f[k][0]].append(k.result())
    for ma, b in gom.items():
        pd.concat(b).sort_values(["cach", "lan"], kind="stable").to_csv(THU_MUC_DU_DOAN / f"{ma}.csv", index=False)


def doc_du_doan(ma):
    """Dự đoán đã lưu. Mã có đuôi +EM: dời z của từng lô chấm theo tỷ lệ lớp do EM ước lượng, không dùng nhãn."""
    b = pd.read_csv(THU_MUC_DU_DOAN / f"{ma.removesuffix('+EM')}.csv")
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
    ds = [m for m in CAU_HINH if m in ds]
    return pd.DataFrame([tom_tat(m + e) for m in ds for e in ("", "+EM")])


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
