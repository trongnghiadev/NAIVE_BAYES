"""Kiểm tra phân tích khám phá trên dự đoán giả nhỏ, không dùng kết quả kiểm thử."""

import numpy as np
import pandas as pd
import pytest

import run_exploration as rx

CH = {"seed": 42, "kiem_dinh": {"so_bootstrap": 20, "so_hoan_vi": 99, "muc_tin_cay": 0.95}}


@pytest.fixture
def d():
    rng = np.random.default_rng(0)
    n = 200
    b = pd.DataFrame({"y": rng.integers(0, 2, n), "cua_so": np.repeat([1, 2, 3, 4], n // 4), "chu_de": np.tile(["A", "B"], n // 2)})
    for m in ("M9", "M12", "M13", "M7", "M7_alpha_ty_le"):
        b[f"z_{m}"] = rng.normal(size=n)
        b[f"nhan_{m}"] = (b[f"z_{m}"] > 0).astype(int)
    return b


def test_xac_suat_theo_chu_de(d):
    d["z_M9"] = np.where(d["chu_de"] == "A", np.log(9), 0.0)  # P = 0,9 và 0,5
    d["nhan_M9"] = (d["chu_de"] == "A").astype(int)
    b = rx.xac_suat_theo_chu_de(d).set_index("chu_de")
    assert b["p_trung_binh_M9"].tolist() == pytest.approx([0.9, 0.5])
    assert b.loc["A", "recall_M9"] == 1 and b.loc["B", "recall_M9"] == 0
    assert b["m9_sai_tu_tin"].tolist() == [int((d[d["chu_de"] == "A"]["y"] == 0).sum()), 0]


def test_ty_le_doan(d):
    mo_ta = pd.DataFrame({"cua_so": [1, 1, 2, 3, 4], "so_bai_hoc": [10, 10, 20, 30, 40], "ty_le_popular_hoc": [0.5] * 5})
    b = rx.ty_le_doan(d, mo_ta)
    assert b["so_bai_hoc"].tolist() == [10, 20, 30, 40]
    assert b["doan_M9"].mean() == pytest.approx(d["nhan_M9"].mean())


def test_theo_cua_so_gop_dung_cua_so_va_dung_chieu(d):
    d["timedelta"] = np.arange(len(d)) // 5
    d["z_M9"] = np.where(d["y"] == 1, 2.0, -2.0)  # M9 đúng mọi bài, M12 sai mọi bài
    d["z_M12"] = -d["z_M9"]
    d["nhan_M9"], d["nhan_M12"] = d["y"], 1 - d["y"]
    b = rx.theo_cua_so(CH, d).set_index("cua_so")
    assert b["so_bai"].to_dict() == {"1": 50, "2": 50, "3": 50, "4": 50, "2-5": 150, "3-5": 100}
    assert (b["macro_f1_hieu"] == 1).all() and (b["log_loss_hieu"] < 0).all()
