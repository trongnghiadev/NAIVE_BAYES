"""Phân tích KHÁM PHÁ, nghĩ ra SAU KHI đã xem kết quả kiểm thử (ngày 22).

Không thuộc sáu kiểm định đã chỉ định và không có p-value: chỉ giúp mô tả những điểm bất thường trong bảng chính.
Chỉ đọc dự đoán đã lưu trong results/kiem_thu/; không học lại mô hình, không đổi tham số.

Chạy: docker compose run --rm lab python src/run_exploration.py
Sinh: results/phan_tich/kham_pha_*.csv
"""

import json

import numpy as np
import pandas as pd

from calibration import log_p_tu_log_odds
from data import GOC_REPO, ghi_csv
from locked_config import TEN_KHOA
from run_analysis import KET_QUA, doc_cham
from run_final import bang_cap, chi_so_mo_hinh

NHAN = "khám phá, sau khi xem kết quả"


def p_popular(d, ma):
    return np.exp(log_p_tu_log_odds(d[f"z_{ma}"].to_numpy())[:, 1])


def theo_cua_so(ch, d, cap=("M12", "M9")):
    """Hiệu M9 - M12 ở từng cửa sổ T1 và khi gộp các cửa sổ 2-5, 3-5; khoảng tin cậy theo khối ngày."""
    nhom = {str(k): d[d["cua_so"] == k] for k in sorted(d["cua_so"].unique())} | {"2-5": d[d["cua_so"] >= 2], "3-5": d[d["cua_so"] >= 3]}
    return pd.concat([bang_cap(g, [cap], ch, 5, theo_ngay=True).assign(cua_so=k, so_bai=len(g)) for k, g in nhom.items()])


def ty_le_doan(d, mo_ta, ds=("M9", "M12", "M7", "M7_alpha_ty_le")):
    """Tỷ lệ Popular lúc học, lúc chấm và tỷ lệ mô hình đoán Popular ở từng cửa sổ T1."""
    hoc = mo_ta.drop_duplicates("cua_so").set_index("cua_so")[["so_bai_hoc", "ty_le_popular_hoc"]]
    return pd.DataFrame([{"cua_so": k, **hoc.loc[k], "ty_le_popular_cham": g["y"].mean(), **{f"doan_{m}": g[f"nhan_{m}"].mean() for m in ds}}
                         for k, g in d.groupby("cua_so")])


def xac_suat_theo_chu_de(d, ds=("M9", "M12", "M13")):
    """Xác suất trung bình so với tỷ lệ Popular thật của từng chủ đề, recall và số lỗi tự tin từ 0,8 của M9."""
    dong = []
    for ten, g in d.groupby("chu_de"):
        p = p_popular(g, "M9")
        sai = (np.maximum(p, 1 - p) >= 0.8) & (g["nhan_M9"] != g["y"]).to_numpy()
        dong.append({"chu_de": ten, "so_bai": len(g), "ty_le_popular": g["y"].mean(), **{f"p_trung_binh_{m}": p_popular(g, m).mean() for m in ds},
                     **{f"recall_{m}": chi_so_mo_hinh(g, m)["recall"] for m in ds}, "m9_sai_tu_tin": int(sai.sum())})
    return pd.DataFrame(dong)


def main():
    ch = json.loads((GOC_REPO / "configs" / TEN_KHOA).read_text(encoding="utf-8"))
    cham = doc_cham(KET_QUA / "kiem_thu")
    d, t1 = cham["test"]["du_doan.csv"], cham["t1"]["du_doan.csv"]
    bang = {"t1_m9_m12": theo_cua_so(ch, t1), "t1_ty_le_doan": ty_le_doan(t1, cham["t1"]["mo_ta_va_thoi_gian.csv"]),
            "chu_de": xac_suat_theo_chu_de(d),
            "cap_them": bang_cap(d, [("M3", "M6_10"), ("M2", "M3"), ("M6_10", "M12"), ("M6_10", "M13")], ch, 6)}
    for ten, b in bang.items():
        ghi_csv(b.assign(ghi_chu=NHAN).round(6), KET_QUA / "phan_tich" / f"kham_pha_{ten}.csv")
        print(f"--- {ten}\n{b.round(4).to_string(index=False)}")


if __name__ == "__main__":
    main()
