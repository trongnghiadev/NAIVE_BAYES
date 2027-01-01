"""Kiểm tra M8, A1, A2 và số đối chiếu ngày 17."""

import numpy as np
import pandas as pd
import pytest

import run_ablation as ra
import split
from categorical_nb import QuyTrinhPhanLoai
from evaluation import chay_cv
from feature_selection import QuyTrinhChonBien, xep_hang
from feature_sets import CO_MA_AM
from run_gaussian import tao as tao_gaussian


@pytest.fixture(scope="module")
def train():
    return *split.doc_phan("train"), split.doc_fold()


def test_12_bien_nghi_ngo(train):
    nn = ra.bien_nghi_ngo(train[0])
    assert len(nn) == 12 and sum(c.startswith("kw_") for c in nn) == 9


def test_fs2_giu_0_1(train):
    F = ra.fs2_giu_0_1(train[0])
    assert F.shape[1] == 58 and set(CO_MA_AM.values()) <= set(F) and "is_weekend" not in F  # 58 + 4 cờ - 1 - 3
    tao_gaussian("M3").fit(F.iloc[:3000], train[1].iloc[:3000])  # Gaussian nhận được bộ này


@pytest.mark.parametrize("k", [10, 58])
def test_muc_tieu_alpha_chon_bien_khop_chay_cv(train, k):
    X, y = train[0].iloc[:4000], train[1].iloc[:4000]
    fold = [(np.flatnonzero(np.arange(4000) % 2 != i), np.flatnonzero(np.arange(4000) % 2 == i)) for i in (0, 1)]
    cot = [xep_hang(X.iloc[h], y.iloc[h], *ra.EF3)[:k] for h, _ in fold]
    J = ra.MucTieuAlphaChon(X, y, fold, ra.EF3, cot)
    cs = chay_cv(X, y, fold, lambda: QuyTrinhChonBien(k, *ra.EF3, 50.0)).chi_so
    assert J(np.log10(50.0)) == pytest.approx(cs["log_loss"].mean(), abs=1e-11)


def test_so_doi_chieu_mi(train):
    """🔢 10 khoảng, alpha = 1: Macro-F1 0,630; 0,648; 0,643; 0,646 với k = 10, 20, 30, 40."""
    for k, mong_doi in ((10, 0.6301), (20, 0.6476), (30, 0.6431), (40, 0.6457)):
        kq = chay_cv(*train, lambda: QuyTrinhChonBien(k, *ra.EF10))
        assert kq.chi_so["macro_f1"].mean() == pytest.approx(mong_doi, abs=6e-5)


def test_so_doi_chieu_a2(train):
    """🔢 M6 10 khoảng, bỏ 12 biến: 0,782 / 0,614; AUC 0,661."""
    X, y, fold = train
    cs = chay_cv(X.drop(columns=ra.bien_nghi_ngo(X)), y, fold, lambda: QuyTrinhPhanLoai(*ra.EF10)).chi_so.mean()
    assert (cs["log_loss_chan"], cs["macro_f1"], cs["roc_auc"]) == (
        pytest.approx(0.782, abs=6e-4), pytest.approx(0.614, abs=6e-4), pytest.approx(0.661, abs=6e-4))


def test_ket_qua_da_luu():
    """k = 58 phải trùng M7; bảng thứ hạng có đủ mô hình của bảng độ bền trong đề cương 5.4."""
    b = pd.read_csv(ra.THU_MUC_KET_QUA / "m8_tong_hop.csv").set_index("cau_hinh")
    m7 = pd.read_csv(ra.THU_MUC_O1 / "chi_so_fold.csv").query("cau_hinh == 'M7'")["log_loss"].mean()
    assert b.loc["M8_mi_58", "log_loss"] == pytest.approx(m7, abs=2e-6)
    assert b.loc["M8_mi_58", "log_loss"] == b.loc["M8_mrmr_58", "log_loss"]
    assert {"M1", "M3", "M6", "M7", "M10", "M12"} <= set(pd.read_csv(ra.THU_MUC_KET_QUA / "a2_thu_hang.csv")["cau_hinh"])
