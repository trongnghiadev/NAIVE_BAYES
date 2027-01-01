"""Chấm các phương án cải tiến trên test ngẫu nhiên, MỘT lần, sau khi khóa (report/31). Phân tích bổ sung, làm sau v1.0.

1. Khóa: docker compose run --rm lab python src/run_final_improvement.py --khoa MÃ [MÃ ...]   (tối đa 3; chỉ đọc TRAIN)
   Sinh configs/khoa_cai_tien.json. Commit, gắn tag 'khoa-cai-tien', push.
2. Chạy khô (chỉ TRAIN, KHÔNG phải kết quả): --chay-kho MÃ [MÃ ...]
3. Chấm: --cham. Chỉ chạy được khi có tag và chưa có results/kiem_thu_cai_tien/du_doan.csv.
   Dự đoán từng bài được ghi trước khi tính chỉ số. Mọi lần chạy để lại dòng trong nhat_ky_chay.jsonl.

Mô hình học trên toàn bộ TRAIN. Biến thứ hạng 60 ngày của bài test nhìn các bài đăng trước (cả TRAIN và test), không dùng nhãn.
Lượt chia sẻ của bài test bị thay bằng NaN trước khi vào mô hình.
"""

import run_research_data as rd  # đặt số luồng trước khi nạp NumPy

import argparse
import hashlib
import json

import numpy as np
import pandas as pd

from calibration import log_p_tu_log_odds
from data import GOC_REPO, ghi_csv
from evaluation import chi_so
from hypothesis_tests import bootstrap, hoan_vi_macro_f1, hoan_vi_trung_binh, holm, khoang_tin_cay, thanh_phan
from run_final import NhatKy
from run_research_abstain import MUC_TIEU, do_chac, khoang_hieu, muc_tu_choi
from split import co_tag_khoa, doc_file_chia, doc_fold, doc_mo_ta, doc_mo_ta_train, doc_phan, doc_url, doc_url_train

KHOA = GOC_REPO / "configs" / "khoa_cai_tien.json"
TAG = "khoa-cai-tien"
RA = GOC_REPO / "results" / "kiem_thu_cai_tien"
CU = GOC_REPO / "results" / "kiem_thu" / "test" / "du_doan.csv"
DOI_CHUNG = ("M9", "M12", "M13")
NGUON = ("calibration.py", "data_nb.py", "local_nb.py", "research_nb.py", "run_final_improvement.py", "run_research.py", "run_research_data.py", "preprocessing.py", "discretization.py", "split.py")


def sha(f):
    return hashlib.sha256(f.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def khoa(ds):
    if KHOA.exists() or co_tag_khoa(ten=TAG):
        raise SystemExit("DỪNG: đã khóa, không ghi đè.")
    if not 1 <= len(ds) <= 3 or any(m not in {*rd.CAU_HINH, *rd.TRUNG_BINH} for m in ds):
        raise SystemExit("Cần 1 đến 3 mã có trong run_research_data.py.")
    muc = {m: {str(q): muc_tu_choi(g.loc[g["cach"] == "5_fold", "z"], q) for q in MUC_TIEU} for m in ds for g in [rd.doc(m)]}
    noi_dung = {"phuong_an": ds, "doi_chung": list(DOI_CHUNG), "tieu_chi": "Log Loss thấp hơn M9, hoán vị hai phía 9999 lần, p sau Holm trên các phương án < 0,05",
                "muc_chua_chac": muc, "seed": 2029, "sha256": {n: sha(GOC_REPO / "src" / n) for n in NGUON}}
    KHOA.write_text(json.dumps(noi_dung, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(KHOA.read_text(encoding="utf-8"))


def du_doan(ds, X, y, ngay, shares, url, hoc, cham, thu_muc):
    """Dự đoán của các bài cham khi học từ hoc. shares và nhãn của bài cham không đến được mô hình."""
    shares = shares.astype(float).copy()
    shares.iloc[cham] = np.nan
    y_an = y.copy()
    y_an.iloc[cham] = 0
    rd.DL.update(shares=shares, url=url)
    rd.chay(list(dict.fromkeys(g for m in ds for g in rd.thanh_vien(m))), X, y_an, ngay, {"test": [(hoc, cham)]}, thu_muc)
    d = pd.DataFrame({"dong_csv": X.index[cham], "y": y.iloc[cham].to_numpy(), "timedelta": ngay.iloc[cham].to_numpy()}).set_index("dong_csv")
    for m in ds:
        d[f"z_{m}"] = rd.doc(m, thu_muc).set_index("dong_csv")["z"].reindex(d.index)
    if not np.isfinite(d.to_numpy(dtype=float)).all():
        raise ValueError("Dự đoán có NaN hoặc vô hạn")
    return d.reset_index()


def danh_gia(d, ds, doi_chung, muc, seed):
    rng, v, cs, kd, tc = np.random.default_rng(seed), d["y"].to_numpy(), [], [], []
    z = {m: d[f"z_{m}"].to_numpy() for m in [*doi_chung, *ds]}
    lp = {m: log_p_tu_log_odds(a) for m, a in z.items()}
    tp = {m: thanh_phan(v, z[m] >= 0, lp[m][:, 1], lp[m][:, 0]) for m in z}
    bt = dict(zip(z, bootstrap(list(tp.values()), 9999, rng, None)))
    for m in z:
        r = {k: x for k, x in chi_so(v, lp[m]).items() if k in ("accuracy", "macro_f1", "roc_auc", "log_loss", "brier", "ece")}
        duoi, tren = khoang_tin_cay(bt[m]["macro_f1"])
        cs.append({"mo_hinh": m, "so_bai": len(v)} | r | {"macro_f1_duoi": duoi, "macro_f1_tren": tren})
    for m in ds:
        for a in doi_chung:
            for k, (h, p) in {"log_loss": hoan_vi_trung_binh(tp[a][:, 4], tp[m][:, 4], 9999, rng), "macro_f1": hoan_vi_macro_f1(v, z[a] >= 0, z[m] >= 0, 9999, rng)}.items():
                duoi, tren = khoang_tin_cay(bt[m][k] - bt[a][k])
                kd.append({"a": a, "b": m, "chi_so": k, "hieu": h, "ktc_duoi": duoi, "ktc_tren": tren, "p": p})
        dung = ((z[m] >= 0) == v).astype(float)
        for q, c in muc.get(m, {}).items():
            t = do_chac(z[m]) >= c
            lo, hi = khoang_hieu(dung, t, np.arange(len(v)), rng)
            tc.append({"mo_hinh": m, "muc_tieu": float(q), "ty_le_tra_loi": t.mean(), "dung_moi_bai": dung.mean(), "dung_tra_loi": dung[t].mean(), "hieu_duoi": lo, "hieu_tren": hi})
    kd = pd.DataFrame(kd)
    chinh = (kd["a"] == doi_chung[0]) & (kd["chi_so"] == "log_loss")
    kd.loc[chinh, "p_holm"] = holm(kd.loc[chinh, "p"])
    kd.loc[chinh, "dat"] = (kd.loc[chinh, "p_holm"] < 0.05) & (kd.loc[chinh, "hieu"] < 0)
    return {"chi_so": pd.DataFrame(cs).round(6), "kiem_dinh": kd.round(6), "chua_chac": pd.DataFrame(tc).round(6)}


def chay_kho(ds):
    """Fold cuối của TRAIN đóng vai test; đối chứng là C0."""
    X, y = doc_phan("train")
    hoc, cham = doc_fold()[-1]
    d = du_doan([*ds, "C0"], X, y, doc_mo_ta_train()["timedelta"], doc_mo_ta_train()["shares"], doc_url_train(), hoc, cham, rd.DU_DOAN / "chay_kho_cai_tien")
    return danh_gia(d, ds, ["C0"], {m: {"0.5": 0.15} for m in ds}, 1)


def cham():
    if not co_tag_khoa(ten=TAG) or not KHOA.exists():
        raise SystemExit(f"DỪNG: chưa khóa, thiếu tag '{TAG}' hoặc {KHOA.name}.")
    nk, k = NhatKy(RA / "nhat_ky_chay.jsonl"), json.loads(KHOA.read_text(encoding="utf-8"))
    khac = [n for n, h in k["sha256"].items() if sha(GOC_REPO / "src" / n) != h]
    if khac:
        raise SystemExit(f"DỪNG: mã đã đổi sau khi khóa: {khac}")
    if (RA / "du_doan.csv").exists():
        d = pd.read_csv(RA / "du_doan.csv")
        nk.ghi("test", "tinh_lai_chi_so")
    else:
        if nk.co("test", "bat_dau"):
            raise SystemExit("DỪNG: lần trước đã bắt đầu nhưng chưa ghi dự đoán; phải xem lại nhật ký bằng tay.")
        nk.ghi("test", "bat_dau", phuong_an=k["phuong_an"])
        (Xh, yh), (Xk, yk) = doc_phan("train"), doc_phan("test", cho_phep_test=True)
        mt = pd.concat([doc_mo_ta_train(), doc_mo_ta("test", cho_phep_test=True)])
        X, y = pd.concat([Xh, Xk]), pd.concat([yh, yk])
        assert X.index.is_unique and X.index.equals(mt.index) and set(Xk.index) == set(doc_file_chia("chia_ngau_nhien.csv").query("tap == 'test'")["dong_csv"])
        d = du_doan(k["phuong_an"], X, y, mt["timedelta"], mt["shares"], pd.concat([doc_url_train(), doc_url("test", cho_phep_test=True)]), np.arange(len(Xh)), np.arange(len(Xh), len(X)), rd.DU_DOAN / "test_cai_tien")
        cu = pd.read_csv(CU).set_index("dong_csv").loc[d["dong_csv"]]
        assert np.array_equal(cu["y"], d["y"])
        for m in k["doi_chung"]:
            d[f"z_{m}"] = cu[f"z_{m}"].to_numpy()
        ghi_csv(d, RA / "du_doan.csv")
        nk.ghi("test", "da_ghi_du_doan", sha256=sha(RA / "du_doan.csv"))
    ra = danh_gia(d, k["phuong_an"], k["doi_chung"], k["muc_chua_chac"], k["seed"])
    for ten, b in ra.items():
        ghi_csv(b, RA / f"{ten}.csv")
    nk.ghi("test", "xong")
    return ra


def main():
    p = argparse.ArgumentParser(description=__doc__)
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--khoa", nargs="+")
    g.add_argument("--chay-kho", nargs="+")
    g.add_argument("--cham", action="store_true")
    a = p.parse_args()
    if a.khoa:
        return khoa(a.khoa)
    for ten, b in (chay_kho(a.chay_kho) if a.chay_kho else cham()).items():
        print(f"--- {ten}\n{b.round(4).to_string(index=False)}")


if __name__ == "__main__":
    main()
