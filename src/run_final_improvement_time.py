"""Chấm ba phương án đã khóa trên T1 (năm cửa sổ mở rộng) và T2 (bài mới), MỘT lần (report/34). Phân tích bổ sung.

Chạy khô (chỉ TRAIN, KHÔNG phải kết quả): docker compose run --rm lab python src/run_final_improvement_time.py --chay-kho
Chấm: --cham. Cần tag 'khoa-cai-tien' và 'khoa-cai-tien-thoi-gian'; mã mô hình phải trùng mã băm đã khóa.
Chia cửa sổ như run_final.py. Mỗi cửa sổ học lại từ đầu, chỉ thấy bài của phần học và phần chấm; nhãn và lượt chia sẻ của
phần chấm bị che. Khi dự đoán đã lưu, --cham chỉ tính lại chỉ số.
"""

import run_final_improvement as fi  # đặt số luồng trước khi nạp NumPy

import argparse
import json

import numpy as np
import pandas as pd

from calibration import log_p_tu_log_odds
from data import GOC_REPO, ghi_csv
from evaluation import chi_so
from hypothesis_tests import bootstrap, khoang_tin_cay, thanh_phan
from locked_config import MoHinhKhoa
from run_final import NguonKho, NguonThat, NhatKy
from split import co_tag_khoa, doc_file_chia, doc_fold, doc_mo_ta, doc_mo_ta_train, doc_phan, doc_url, doc_url_train

TAG = "khoa-cai-tien-thoi-gian"
RA = GOC_REPO / "results" / "kiem_thu_cai_tien_thoi_gian"
CU = GOC_REPO / "results" / "kiem_thu"
MOC = "M9_hoc_lai_T"                      # mô hình cuối, học lại cả T trong từng cửa sổ như ba phương án
DOI_CHUNG = (MOC, "M9", "M12", "M13")     # M13 chưa từng chấm trên T1, T2; dùng đúng tham số đã khóa
SO_PHEP = 6                               # 3 phương án x 2 tập
B, SEED = 9999, 2030


def du_doan(phan, cua_so, ds, X, y, mt, url, khoa, goc):
    """Dự đoán mọi cửa sổ. X, y, mt, url chứa đủ bài; mỗi cửa sổ chỉ đưa vào các bài của nó."""
    ra = []
    for i, (Xh, _, Xk, _, _) in enumerate(cua_so, 1):
        h, k = Xh.index, Xk.index
        assert not set(h) & set(k) and mt.loc[h, "timedelta"].min() > mt.loc[k, "timedelta"].max(), "phần học phải cũ hơn phần chấm"
        c = h.append(k)
        d = fi.du_doan(ds, X.loc[c], y.loc[c], mt.loc[c, "timedelta"], mt.loc[c, "shares"], url.loc[c], np.arange(len(h)), np.arange(len(h), len(c)), goc / f"{phan}_{i}")
        d["z_M13"] = MoHinhKhoa(khoa["mo_hinh"]["M13"]).fit(Xh, y.loc[h]).log_odds(X.loc[d["dong_csv"]])
        d.insert(0, "cua_so", i)
        ra.append(d)
        print(f"{phan} cửa sổ {i}: học {len(h)}, chấm {len(k)}", flush=True)
    return pd.concat(ra, ignore_index=True)


def danh_gia(phan, d, ds, doi_chung, muc, nhom=None):
    """Chỉ số gộp, hiệu kèm khoảng tin cậy bootstrap theo ngày đăng. Khoảng của tiêu chí chính chia mức 5% cho SO_PHEP."""
    rng, v, cs, hs, tc = np.random.default_rng(SEED), d["y"].to_numpy(), [], [], []
    z = {m: d[f"z_{m}"].to_numpy() for m in [*doi_chung, *ds]}
    lp = {m: log_p_tu_log_odds(a) for m, a in z.items()}
    bt = dict(zip(z, bootstrap([thanh_phan(v, z[m] >= 0, lp[m][:, 1], lp[m][:, 0]) for m in z], B, rng, d["timedelta"])))
    diem = {m: {k: x for k, x in chi_so(v, lp[m]).items() if k in ("accuracy", "macro_f1", "roc_auc", "log_loss", "brier", "ece")} for m in z}
    dau = {"phan": phan, "nhom": nhom or "tat_ca"}
    for m in z:
        lo, hi = khoang_tin_cay(bt[m]["macro_f1"])
        cs.append(dau | {"mo_hinh": m, "so_bai": len(v), "so_ngay": d["timedelta"].nunique()} | diem[m] | {"macro_f1_duoi": lo, "macro_f1_tren": hi})
    for m in ds:
        for a in doi_chung:
            for k in ("log_loss", "macro_f1"):
                e = bt[m][k] - bt[a][k]
                (lo, hi), (lo2, hi2) = khoang_tin_cay(e), khoang_tin_cay(e, 1 - 0.05 / SO_PHEP)
                r = dau | {"a": a, "b": m, "chi_so": k, "hieu": diem[m][k] - diem[a][k], "ktc_duoi": lo, "ktc_tren": hi}
                if a == doi_chung[0] and k == "log_loss" and nhom is None:
                    r |= {"chinh_duoi": lo2, "chinh_tren": hi2, "dat": hi2 < 0}
                hs.append(r)
        dung = ((z[m] >= 0) == v).astype(float)
        for q, c in muc.get(m, {}).items():
            t = fi.do_chac(z[m]) >= c
            lo, hi = fi.khoang_hieu(dung, t, d["timedelta"].to_numpy(), rng)
            tc.append(dau | {"mo_hinh": m, "muc_tieu": float(q), "ty_le_tra_loi": t.mean(), "dung_moi_bai": dung.mean(), "dung_tra_loi": dung[t].mean(), "hieu_duoi": lo, "hieu_tren": hi})
    return cs, hs, tc


def tung_cua_so(phan, d, ds):
    return [{"phan": phan, "cua_so": i, "mo_hinh": m, "so_bai": len(g), "ty_le_popular": g["y"].mean()} |
            {k: x for k, x in chi_so(g["y"].to_numpy(), log_p_tu_log_odds(g[f"z_{m}"].to_numpy())).items() if k in ("macro_f1", "roc_auc", "log_loss")}
            for i, g in d.groupby("cua_so") for m in ds]


def chay_kho():
    """Cửa sổ T1 giả đầu tiên, chỉ lấy bài TRAIN."""
    khoa, ch = json.loads((GOC_REPO / "configs" / "khoa.json").read_text(encoding="utf-8")), json.loads(fi.KHOA.read_text(encoding="utf-8"))
    (X, y), mt, ds = doc_phan("train"), doc_mo_ta_train(), ch["phuong_an"]
    cs = NguonKho(X, y, mt, doc_fold()[-1]).cua_so("t1", khoa)[:1]
    d = du_doan("kho", cs, ds, X, y, mt, doc_url_train(), khoa, fi.rd.DU_DOAN / "chay_kho_thoi_gian")
    for b in danh_gia("kho", d, ds, ["M13"], ch["muc_chua_chac"]):
        print(pd.DataFrame(b).round(4).to_string(index=False))


def cham():
    if not (co_tag_khoa(ten=fi.TAG) and co_tag_khoa(ten=TAG)):
        raise SystemExit(f"DỪNG: cần tag '{fi.TAG}' và '{TAG}'.")
    ch = json.loads(fi.KHOA.read_text(encoding="utf-8"))
    khac = [n for n, h in ch["sha256"].items() if fi.sha(GOC_REPO / "src" / n) != h]
    if khac:
        raise SystemExit(f"DỪNG: mã đã đổi sau khi khóa: {khac}")
    nk, ds, co = NhatKy(RA / "nhat_ky_chay.jsonl"), ch["phuong_an"], all((RA / f"du_doan_{p}.csv").exists() for p in ("t1", "t2"))
    if not co:
        if nk.co("t1", "bat_dau"):
            raise SystemExit("DỪNG: lần trước đã bắt đầu nhưng chưa ghi đủ dự đoán; phải xem lại nhật ký bằng tay.")
        khoa = json.loads((GOC_REPO / "configs" / "khoa.json").read_text(encoding="utf-8"))
        phan = ("t1", "t2")
        nk.ghi("t1", "bat_dau", phuong_an=ds)
        X, y = (pd.concat(b) for b in zip(*(doc_phan(p, cho_phep_test=True) for p in phan)))
        mt, url = (pd.concat([f(p, cho_phep_test=True) for p in phan]) for f in (doc_mo_ta, doc_url))
        for p in phan:
            d = du_doan(p, NguonThat(True).cua_so(p, khoa), ds, X, y, mt, url, khoa, fi.rd.DU_DOAN / "cai_tien_thoi_gian")
            cu = pd.read_csv(CU / p / "du_doan.csv").set_index("dong_csv").loc[d["dong_csv"]]
            assert len(cu) == len(pd.read_csv(CU / p / "du_doan.csv")) and (cu[["cua_so", "y"]].to_numpy() == d[["cua_so", "y"]].to_numpy()).all()
            for m in DOI_CHUNG[:3]:
                d[f"z_{m}"] = cu[f"z_{m}"].to_numpy()
            ghi_csv(d, RA / f"du_doan_{p}.csv")
            nk.ghi(p, "da_ghi_du_doan", sha256=fi.sha(RA / f"du_doan_{p}.csv"))
    ngau_nhien = set(doc_file_chia("chia_ngau_nhien.csv").query("tap == 'test'")["dong_csv"])
    cs, hs, tc, tw = [], [], [], []
    for p in ("t1", "t2"):
        d = pd.read_csv(RA / f"du_doan_{p}.csv")
        for nhom, g in ((None, d), ("chua_dung_khi_phat_trien", d[d["dong_csv"].isin(ngau_nhien)])):
            for l, b in zip((cs, hs, tc), danh_gia(p, g, ds, DOI_CHUNG, ch["muc_chua_chac"], nhom)):
                l += b
        tw += tung_cua_so(p, d, [*DOI_CHUNG, *ds])
    for ten, b in {"chi_so": cs, "hieu": hs, "chua_chac": tc, "cua_so": tw}.items():
        ghi_csv(pd.DataFrame(b).round(6), RA / f"{ten}.csv")
        print(f"--- {ten}\n{pd.DataFrame(b).round(4).to_string(index=False)}")
    nk.ghi("t2", "tinh_lai_chi_so" if co else "xong")


if __name__ == "__main__":
    a = argparse.ArgumentParser(description=__doc__)
    g = a.add_mutually_exclusive_group(required=True)
    g.add_argument("--chay-kho", action="store_true")
    g.add_argument("--cham", action="store_true")
    chay_kho() if a.parse_args().chay_kho else cham()
