"""Giá trị chính xác của biến số có mang thông tin ngoài khoảng chứa nó không? (report/31). Khám phá, phần phát triển.

Chạy: docker compose run --rm lab python src/run_exact_values.py
Sinh: results/nghien_cuu_du_lieu/gia_tri_chinh_xac.csv
"""

import run_research as rr  # đặt số luồng trước khi nạp NumPy

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from calibration import fold_trong
from data import ghi_csv
from local_nb import GiaTri
from run_research_data import THU_MUC
from preprocessing import BIEN_SO


def main():
    X, y, _ = rr.doc_phat_trien()
    v, a, b, phu = y.to_numpy(), np.empty((len(y), len(BIEN_SO))), np.empty((len(y), len(BIEN_SO))), np.empty((len(y), len(BIEN_SO)))
    for hoc, kd in fold_trong(X, y):
        for Z, kappa in ((a, 1e12), (b, 10.0)):
            g = GiaTri(kappa).fit(X.iloc[hoc], v[hoc], np.ones(len(hoc)))
            Z[kd] = g.transform(X.iloc[kd])
        phu[kd] = g.so_lan(X.iloc[kd]) >= 3
    t = [(c, X[c].nunique(), phu[:, i].mean(), roc_auc_score(v, a[:, i]), roc_auc_score(v, b[:, i])) for i, c in enumerate(g.cot_)]
    d = pd.DataFrame(t, columns=["bien", "so_gia_tri", "ty_le_bai_co_gia_tri_gap_lai", "auc_20_khoang", "auc_gia_tri"])
    d["hieu"] = d["auc_gia_tri"] - d["auc_20_khoang"]
    d = d.sort_values("hieu", ascending=False).round(6)
    ghi_csv(d, THU_MUC / "gia_tri_chinh_xac.csv")
    print(d.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
