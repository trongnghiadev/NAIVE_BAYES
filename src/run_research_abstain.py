"""Bài gần ngưỡng 1.400: AUC trong vùng, và chỉ kết luận khi đủ chắc chắn (report/30). Khám phá, chỉ dùng TRAIN.

Chạy: docker compose run --rm lab python src/run_research_abstain.py --vung      (sau run_research_data.py --chay các mã ở report/30)
      docker compose run --rm lab python src/run_research_abstain.py --tu_choi   (sau run_research_data.py --kiem-chung)
Sinh: results/nghien_cuu_du_lieu/{vung_gan_nguong,tu_choi}.csv, tu_choi.png
"""

import run_research_data as rd  # đặt số luồng trước khi nạp NumPy

import argparse

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, roc_auc_score

from data import ghi_csv
from split import doc_mo_ta_train

VUNG = (1200, 1700)
MUC_TIEU = (0.8, 0.5)
MO_HINH = ("SEL20_LICH_BO", "C0", "TB_3")


def do_chac(z):
    """|p - 0,5| với p = sigmoid(z)."""
    return np.abs(0.5 * np.tanh(np.asarray(z) / 2))


def muc_tu_choi(z, muc_tieu):
    """Mức để tỷ lệ muc_tieu số bài có độ chắc không nhỏ hơn mức; không dùng nhãn."""
    return float(np.quantile(do_chac(z), 1 - muc_tieu))


def muc_theo_ky(g, cham, muc_tieu):
    """Mức cho từng bài của cham: lấy từ các bài của g thuộc kỳ trước; NaN nếu chưa có quá khứ. timedelta lớn là bài cũ."""
    ra = np.full(len(cham), np.nan)
    for k in np.unique(cham["lan"]):
        t = (cham["lan"] == k).to_numpy()
        cu = g[g["ngay"] > cham.loc[t, "ngay"].max()]
        if len(cu):
            ra[t] = muc_tu_choi(cu["z"], muc_tieu)
    return ra


def khoang_hieu(dung, tra_loi, nhom, rng, B=9999):
    """Khoảng 95% của (tỷ lệ đúng ở bài được trả lời - tỷ lệ đúng ở mọi bài), bootstrap theo nhóm."""
    _, i = np.unique(nhom, return_inverse=True)
    n = i.max() + 1
    c = np.column_stack([np.bincount(i, w, n) for w in (dung * tra_loi, tra_loi * 1.0, dung * 1.0, np.ones(len(dung)))])
    a = np.stack([rng.multinomial(n, np.full(n, 1 / n)) for _ in range(B)]) @ c
    return np.quantile(a[:, 0] / a[:, 1] - a[:, 2] / a[:, 3], [0.025, 0.975])


def vung(shares, ds):
    rng, ra, goc = np.random.default_rng(30), [], None
    for ma in ds:
        g = rd.doc(ma)
        g = g[g["cach"] == "5_fold"]
        k = shares.loc[g["dong_csv"]].between(*VUNG, inclusive="left").to_numpy()
        y, z = g["y"].to_numpy()[k], g["z"].to_numpy()[k]
        goc = (y, z) if goc is None else goc
        assert np.array_equal(goc[0], y)
        h = []
        for _ in range(999):
            i = rng.integers(0, len(y), len(y))
            h.append([roc_auc_score(y[i], z[i]), roc_auc_score(y[i], z[i]) - roc_auc_score(y[i], goc[1][i])])
        q = np.quantile(h, [0.025, 0.975], axis=0)
        ra.append({"cau_hinh": ma, "so_bai": len(y), "ty_le_popular": y.mean(), "auc_vung": roc_auc_score(y, z), "auc_duoi": q[0, 0], "auc_tren": q[1, 0],
                   "hieu": roc_auc_score(y, z) - roc_auc_score(*goc), "hieu_duoi": q[0, 1], "hieu_tren": q[1, 1]})
    b = pd.DataFrame(ra).round(6)
    ghi_csv(b, rd.THU_MUC / "vung_gan_nguong.csv")
    print(b.round(4).to_string(index=False))


def tu_choi(shares):
    rng, ra = np.random.default_rng(31), []
    for ma in MO_HINH:
        pt, kc = rd.doc(ma), rd.doc(ma, rd.DU_DOAN / "kiem_chung")
        for cach in ("ngau_nhien", "hang_thang"):
            g = kc[kc["cach"] == cach].reset_index(drop=True)
            for mt in MUC_TIEU:
                m = np.full(len(g), muc_tu_choi(pt.loc[pt["cach"] == "5_fold", "z"], mt)) if cach == "ngau_nhien" else muc_theo_ky(pt[pt["cach"] == cach], g, mt)
                co = np.isfinite(m)
                h, t = g[co], do_chac(g["z"])[co] >= m[co]
                y, d = h["y"].to_numpy(), (h["z"] >= 0).to_numpy()
                dung, gan = (d == y).astype(float), shares.loc[h["dong_csv"]].between(*VUNG, inclusive="left").to_numpy()
                lo, hi = khoang_hieu(dung, t, h["ngay"] if cach == "hang_thang" else np.arange(len(h)), rng)
                ra.append({"cau_hinh": ma, "cach": cach, "muc_tieu": mt, "so_bai": len(h), "ty_le_tra_loi": t.mean(), "dung_moi_bai": dung.mean(), "dung_tra_loi": dung[t].mean(), "dung_chua_chac": dung[~t].mean(),
                           "hieu": dung[t].mean() - dung.mean(), "hieu_duoi": lo, "hieu_tren": hi, "macro_f1_tra_loi": f1_score(y[t], d[t], average="macro"),
                           "tra_loi_popular": t[y == 1].mean(), "tra_loi_unpopular": t[y == 0].mean(), "gan_nguong_trong_bai_tra_loi": gan[t].mean(), "gan_nguong_moi_bai": gan.mean(),
                           "dat": abs(t.mean() - mt) <= 0.05 and lo > 0})
    b = pd.DataFrame(ra).round(6)
    ghi_csv(b, rd.THU_MUC / "tu_choi.csv")
    print(b.round(4).to_string(index=False))
    ve()


def ve():
    from eda import CHU, MAU, plt, so_vn
    hinh, truc = plt.subplots(1, 2, figsize=(9.5, 3.4), layout="constrained", sharey=True)
    for a, cach, ten in zip(truc, ("ngau_nhien", "hang_thang"), ("Chia ngẫu nhiên", "Học lại mỗi 30 ngày")):
        for ma, mau, dau, nhan in (("C0", MAU[0], "o", "C0: mô hình cuối"), ("SEL20_LICH_BO", MAU[1], "s", "Naive Bayes chọn biến"), ("TB_3", "#808080", "^", "TB3")):
            g = rd.doc(ma, rd.DU_DOAN / "kiem_chung")
            g = g[g["cach"] == cach]
            dung = ((g["z"] >= 0) == g["y"]).to_numpy()[np.argsort(-do_chac(g["z"]), kind="stable")]
            q = np.arange(0.1, 1.001, 0.1)
            a.plot(100 * q, [100 * dung[:round(x * len(dung))].mean() for x in q], "-", marker=dau, color=mau, markersize=5, label=nhan)
        a.set(xlabel="Tỷ lệ bài được trả lời (%)", title=ten)
        a.yaxis.set_major_formatter(lambda x, _: so_vn(x, 0))
        a.grid(axis="y")
    truc[0].set_ylabel("Đoán đúng (%)")
    truc[0].legend(frameon=False, labelcolor=CHU)
    hinh.savefig(rd.THU_MUC / "tu_choi.png", dpi=200)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--vung", action="store_true")
    p.add_argument("--tu_choi", action="store_true")
    a = p.parse_args()
    shares = doc_mo_ta_train()["shares"]
    if a.vung:
        vung(shares, ("SEL20_LICH_BO", "C0", "TB_3", "NN3", "NN5", "CHUNG_VUNG", "VUNG_NB", "VUNG_GBM", "GBM_L"))
    if a.tu_choi:
        tu_choi(shares)


if __name__ == "__main__":
    main()
