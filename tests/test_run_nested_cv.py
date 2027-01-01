"""Kiểm tra nested CV: không rò rỉ giữa các vòng, T chéo fold, danh sách ứng viên, số đối chiếu ngày 16."""

import numpy as np
import pandas as pd
import pytest

import run_nested_cv as rn
import split
from calibration import Temperature, log_p_tu_log_odds, mat_mat
from categorical_nb import QuyTrinhPhanLoai
from evaluation import chay_cv, ma_tran_nham_lan
from run_gaussian import tao as tao_gaussian
from threshold import tim_nguong

NHO = {"M5_3": rn.UNG_VIEN["M5_3"], "M6_3": rn.UNG_VIEN["M6_3"], "M6_10": rn.UNG_VIEN["M6_10"]}


@pytest.fixture(scope="module")
def train():
    return *split.doc_phan("train"), split.doc_fold()


def test_danh_sach_ung_vien_da_khoa():
    """Đề cương 5.1: đúng mười ứng viên, không có FS1/FS2, M8, E1, E2, đối chứng."""
    assert list(rn.UNG_VIEN) == ["M3", "M5_3", "M5_5", "M5_7", "M5_10", "M6_3", "M6_5", "M6_7", "M6_10", "M11"]
    for ma, tao in rn.UNG_VIEN.items():  # closure không được dùng chung một cấu hình
        if ma[:2] in ("M5", "M6"):
            m = tao()
            assert (m.roi_rac.kieu, m.roi_rac.so_khoang, m.alpha) == (
                "equal_width" if ma[:2] == "M5" else "equal_frequency", int(ma[3:]), 1.0)


def test_log_loss_cheo_khong_dung_fold_dang_cham():
    """Đổi nhãn của một fold chỉ đổi T của các fold KHÁC."""
    g = np.random.default_rng(0)
    u = g.normal(size=900)
    y = (g.random(900) < 1 / (1 + np.exp(-u))).astype(int)
    fold = [(np.flatnonzero(np.arange(900) % 3 != k), np.flatnonzero(np.arange(900) % 3 == k)) for k in range(3)]
    goc = rn.log_loss_cheo(3 * u, y, fold)
    y2 = y.copy()
    y2[fold[0][1][:200]] = 1 - y2[fold[0][1][:200]]
    moi = rn.log_loss_cheo(3 * u, y2, fold)
    assert moi[0][0] == goc[0][0] and moi[1][0] != goc[1][0]
    khac = fold[1][0]
    T = Temperature().fit(3 * u[khac], y[khac]).T_
    assert goc[1] == (T, mat_mat(3 * u[fold[1][1]] / T, y[fold[1][1]]))


def test_quy_trinh_chi_thay_phan_hoc(train):
    """Đổi nhãn và đặc trưng của fold ngoài không đổi lựa chọn, T, tau của vòng trong."""
    X, y, _ = train
    hoc, kd = np.arange(3000), np.arange(3000, 4000)

    def chay(X, y):
        H, yh = X.iloc[hoc], y.iloc[hoc]
        return rn.hoc_quy_trinh(H, yh, rn.cac_fold_trong(H, yh), NHO)

    a = chay(X, y)
    X2, y2 = X.copy(), y.copy()
    X2.iloc[kd] = X2.iloc[kd].to_numpy() * 0
    y2.iloc[kd] = 1 - y2.iloc[kd]
    b = chay(X2, y2)
    assert (a.ma, a.T, a.tau) == (b.ma, b.T, b.tau)
    pd.testing.assert_frame_equal(a.bang, b.bang)


def test_fold_trong_la_phan_hoach_phan_tang(train):
    X, y, fold = train
    H, yh = X.iloc[fold[0][0]], y.iloc[fold[0][0]]
    trong = rn.cac_fold_trong(H, yh)
    assert len(trong) == 3 and sorted(np.concatenate([k for _, k in trong])) == list(range(len(H)))
    assert all(abs(yh.iloc[k].mean() - yh.mean()) < 1e-3 for _, k in trong)


def test_so_doi_chieu(train):
    """🔢 M3: tau 0,185, Macro-F1 0,619 -> 0,639; M6 10 khoảng: 0,531, 0,647 -> 0,649 (gộp 5 fold)."""
    X, y, fold = train
    for tao, tau, truoc, sau in ((lambda: tao_gaussian("M3"), 0.185, 0.619, 0.639),
                                 (lambda: QuyTrinhPhanLoai("equal_frequency", 10), 0.531, 0.647, 0.649)):
        z = chay_cv(X, y, fold, tao).du_doan["log_odds"]
        lp = log_p_tu_log_odds(z)
        k = tim_nguong(np.exp(lp[:, 1]), y)
        assert k.tau == pytest.approx(tau, abs=6e-4) and k.macro_f1 == pytest.approx(sau, abs=6e-4)
        assert rn.chi_so_nguong(y, lp, 0.5)["macro_f1"] == pytest.approx(truoc, abs=6e-4)


def test_ket_qua_da_luu():
    """Số trong results/nested khớp nhau: nhãn theo tau trong file dự đoán cho lại Macro-F1 từng fold."""
    d = pd.read_csv(rn.THU_MUC_KET_QUA / "du_doan_nested.csv")
    b = pd.read_csv(rn.THU_MUC_KET_QUA / "nested_fold.csv").set_index("fold")
    assert len(d) == 31714 and d["dong_csv"].is_unique
    for k, g in d.groupby("fold"):
        c = rn.chi_so_nguong(g["y"], log_p_tu_log_odds(g["log_odds"]), 0.5)
        assert c["macro_f1"] == pytest.approx(b.loc[k, "macro_f1_ngoai_tai_0.5"], abs=1e-6)
        for ten in ("log_loss", "roc_auc", "brier"):
            assert c[ten] == pytest.approx(b.loc[k, ten], abs=2e-6), ten
        tp, fp, fn, tn = ma_tran_nham_lan(g["y"], g["nhan"])
        assert (tp / (2 * tp + fp + fn) + tn / (2 * tn + fp + fn)) == pytest.approx(
            b.loc[k, "macro_f1_ngoai_tai_tau"], abs=1e-6)
