"""Các phép thử độ bền của mô hình TB_3 (report/27, mục 4). Khám phá, chỉ dùng TRAIN.

Chạy: docker compose run --rm lab python src/run_research_robust.py
Sinh: results/nghien_cuu/do_ben_{tan_suat,thanh_phan,chia_lai,xao_nhan,nhom_bien,do_phu}.csv
"""

import run_research as rr  # đặt số luồng trước khi nạp NumPy

from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split

from calibration import log_p_tu_log_odds
from data import ghi_csv
from evaluation import chi_so
from run_research_monthly import cac_ky
from split import doc_mo_ta_train, doc_phan

TAN_SUAT, HAT_GIONG, SO_LAN_XAO = (30, 60, 120, 180), (1, 2, 3, 4, 5), 5
SO_LAN_XAO_NHAN, DO_PHU = 56, (0.1, 0.2, 0.3, 0.5, 0.7, 1.0)
THANH_PHAN = ("C0", "C1", "K20", "K20_S8", "K20_S8_HB", "TB_3")
NHOM = {"từ khóa (kw_*)": ("kw_",), "bài được dẫn (self_reference_*)": ("self_reference_",), "kênh": ("data_channel_",),
        "ngày trong tuần": ("weekday_", "is_weekend"), "chủ đề LDA": ("LDA_",),
        "cảm xúc và chủ quan": ("global_sub", "global_sent", "global_rate", "rate_", "avg_pos", "min_pos", "max_pos", "avg_neg", "min_neg", "max_neg", "title_s", "abs_title"),
        "độ dài, liên kết, ảnh, video": ("n_", "num_", "average_token")}
DL = {}


def thanh_vien(ma):
    return rr.TRUNG_BINH.get(ma, (ma,))


def nhom_cua(cot):
    ra = [g for g, dau in NHOM.items() if cot.startswith(dau)]
    assert len(ra) == 1, (cot, ra)
    return ra[0]


def mot_lan(viec):
    """(khóa, log-odds). khóa = (loại, mã, tham số, lần). Loại nhom_bien trả về log-odds cho từng lần xáo."""
    khoa, hoc, kd = viec
    loai, ma, _, lan = khoa
    X, y, ngay = DL["bo_bien"][ma], *DL["y_ngay"]
    yh = y.iloc[hoc]
    if loai == "xao_nhan":
        yh = pd.Series(np.random.default_rng(1000 + lan).permutation(yh.to_numpy()), yh.index)
    m = rr.CAU_HINH[ma]().fit(X.iloc[hoc], yh, ngay.iloc[hoc])
    K = X.iloc[kd]
    if loai != "nhom_bien":
        return khoa, kd, m.log_odds(K)
    ra = {("không xáo", 0): m.log_odds(K)}
    for i, g in enumerate(NHOM):
        cot = [c for c in X if nhom_cua(c) == g]
        for r in range(SO_LAN_XAO):  # cùng hoán vị cho mọi biến của nhóm và mọi mô hình thành viên
            hv, Z = np.random.default_rng([i, r]).permutation(len(K)), K.copy()
            Z[cot] = K[cot].to_numpy()[hv]
            ra[g, r] = m.log_odds(Z)
    return khoa, kd, ra


def main():
    X, y = doc_phan("train")
    ngay, v = doc_mo_ta_train()["timedelta"], y.to_numpy()
    viec = []
    def them(loai, ds, tham_so, cac_lan):  # noqa: E306
        viec.extend(((loai, g, tham_so, lan), hoc, kd) for g in dict.fromkeys(g for m in ds for g in thanh_vien(m)) for lan, hoc, kd in cac_lan)
    for dai in TAN_SUAT:
        them("thoi_gian", THANH_PHAN if dai == 30 else ("C0", "TB_3"), dai, cac_ky(ngay, 0, dai))
    for s in HAT_GIONG:
        pt, kd = train_test_split(np.arange(len(y)), test_size=rr.TY_LE_XAC_NHAN, stratify=y, random_state=s)
        them("chia_lai", ("C0", "TB_3", "M13", "GBM_HB"), s, [(0, pt, kd)])
    pt, xn = rr.chia()
    them("xao_nhan", ("K20_S8_HB",), 0, [(k, pt, xn) for k in range(SO_LAN_XAO_NHAN)])
    them("nen", ("C0",), 0, [(0, pt, xn)])
    them("nhom_bien", ("TB_3",), 0, [(0, pt, xn)])
    DL.update(y_ngay=(y, ngay), bo_bien={m: rr.bo_bien(X, ngay, m) for m in {k[1] for k, *_ in viec}})
    with ProcessPoolExecutor(7, mp_context=get_context("fork")) as ho:
        ra = {k: (kd, z) for k, kd, z in ho.map(mot_lan, viec)}

    def gop(loai, ma, tham_so):
        """(y, z) gộp mọi lần của một mã."""
        lan = sorted({k[3] for k in ra if k[:3] == (loai, thanh_vien(ma)[0], tham_so)})
        kd = np.concatenate([ra[loai, thanh_vien(ma)[0], tham_so, i][0] for i in lan])
        return v[kd], np.mean([np.concatenate([ra[loai, g, tham_so, i][1] for i in lan]) for g in thanh_vien(ma)], axis=0)

    def dong(loai, ma, tham_so, **them_vao):
        cs = chi_so((q := gop(loai, ma, tham_so))[0], log_p_tu_log_odds(q[1]))
        return them_vao | {"cau_hinh": ma} | {k: cs[k] for k in ("macro_f1", "roc_auc", "log_loss")}

    bang = {"tan_suat": [dong("thoi_gian", m, dai, so_ngay=dai) for dai in TAN_SUAT for m in ("C0", "TB_3")],
            "thanh_phan": [dong("thoi_gian", m, 30) for m in THANH_PHAN],
            "chia_lai": [dong("chia_lai", m, s, hat_giong=s) for s in HAT_GIONG for m in ("C0", "TB_3", "M13", "GBM_HB")]}
    auc = np.array([roc_auc_score(v[xn], ra["xao_nhan", "K20_S8_HB", 0, k][1]) for k in range(SO_LAN_XAO_NHAN)])
    bang["xao_nhan"] = [{"cau_hinh": "K20_S8_HB", "so_lan": len(auc), "auc_trung_binh": auc.mean(), "sai_so_chuan": auc.std(ddof=1) / np.sqrt(len(auc)),
                         "so_lan_tren_0_5": int((auc > 0.5).sum()), "auc_nho_nhat": auc.min(), "auc_lon_nhat": auc.max()}]
    zs = [ra["nhom_bien", g, 0, 0][1] for g in thanh_vien("TB_3")]
    cs = {k: chi_so(v[xn], log_p_tu_log_odds(np.mean([z[k] for z in zs], axis=0))) for k in zs[0]}
    goc = cs["không xáo", 0]
    bang["nhom_bien"] = sorted(({"nhom": g, "so_bien_goc": sum(nhom_cua(c) == g for c in X), "log_loss_tang": np.mean([cs[g, r]["log_loss"] for r in range(SO_LAN_XAO)]) - goc["log_loss"],
                                 "auc_giam": goc["roc_auc"] - np.mean([cs[g, r]["roc_auc"] for r in range(SO_LAN_XAO)])} for g in NHOM), key=lambda d: -d["log_loss_tang"])
    bang["do_phu"] = []  # chỉ trả lời những bài mô hình chắc nhất
    for ma, z in (("C0", ra["nen", "C0", 0, 0][1]), ("TB_3", np.mean([q["không xáo", 0] for q in zs], axis=0))):
        thu_tu = np.argsort(-np.abs(z), kind="stable")
        for q in DO_PHU:
            i = thu_tu[:round(q * len(z))]
            bang["do_phu"].append({"cau_hinh": ma, "ty_le_bai": q, "so_bai": len(i), "accuracy": ((z[i] >= 0) == v[xn][i]).mean()})
    for ten, b in bang.items():
        b = pd.DataFrame(b)
        b = b.round({c: 6 for c in b.select_dtypes("float")})
        ghi_csv(b, rr.THU_MUC / f"do_ben_{ten}.csv")
        print(f"--- {ten}\n{b.round(4).to_string(index=False)}", flush=True)


if __name__ == "__main__":
    main()
