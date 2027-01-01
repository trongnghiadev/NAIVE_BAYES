"""Kiểm tra các khối của vòng nghiên cứu: khớp mô hình cũ, khớp tính tay, không rò rỉ."""

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression

import research_nb as rn
import run_research as rr
import split
from weighted_nb import NBCaiTien


@pytest.fixture(scope="module")
def dl():
    X, y = split.doc_phan("train")
    return X.iloc[:3000], y.iloc[:3000], split.doc_mo_ta_train()["timedelta"].iloc[:3000]


@pytest.mark.parametrize("dau, cu", [("nhiet_do", False), ("trong_so", True)])
def test_khop_mo_hinh_cu(dl, dau, cu):
    """Khối đơn biến 10 khoảng trùng C0, C1 của report/25."""
    X, y, n = dl
    a = rn.MoHinh([rn.DonBien], dau).fit(X[:2400], y[:2400], n[:2400]).log_xac_suat(X[2400:])
    b = NBCaiTien(cu).fit(X[:2400], y[:2400]).log_xac_suat(X[2400:])
    np.testing.assert_allclose(a, b, atol=2e-3)


def test_newton_co_trong_so_bai_khop_sklearn():
    g = np.random.default_rng(0)
    F, s = g.normal(size=(2000, 3)), g.exponential(size=2000)
    y = (g.random(2000) < 1 / (1 + np.exp(-F[:, 0]))).astype(int)
    v = rn.newton(F, y, s, np.full(3, 0.01), np.zeros(3), np.zeros(4))
    m = LogisticRegression(C=1 / (0.01 * s.sum()), tol=1e-12, max_iter=5000).fit(F, y, sample_weight=s)
    np.testing.assert_allclose(v, [*m.coef_[0], m.intercept_[0]], atol=1e-5)


def _gia(n=6000):
    """y phụ thuộc XOR của hai cờ: từng cờ không có thông tin, cặp thì có."""
    g = np.random.default_rng(2)
    a, b, e = (g.integers(0, 2, n) for _ in range(3))
    y = np.where(g.random(n) < 0.9, a ^ b, 1 - (a ^ b))
    ten = ["is_weekend", "weekday_is_monday", "weekday_is_sunday"]
    return pd.DataFrame(dict(zip(ten, (a, b, e)))), pd.Series(y)


def test_cap_bien_tim_ra_tuong_tac():
    X, y = _gia()
    k = rn.CapBien(1).fit(X, y.to_numpy(), np.ones(len(y)))
    assert k.cap_ == [(0, 1)] and k.diem_[0] == pytest.approx(np.log(2) + 0.9 * np.log(0.9) + 0.1 * np.log(0.1), abs=0.02)
    f = k.transform(pd.DataFrame([[0, 1, 0], [1, 1, 0]], columns=X.columns))[:, 0]
    np.testing.assert_allclose(f, [np.log(9), -np.log(9)], atol=0.15)


@pytest.mark.parametrize("khoi", [rn.Tan, rn.Aode, lambda: rn.CapBien(3)])
def test_mo_hinh_phu_thuoc_hoc_duoc_xor(khoi):
    X, y = _gia()
    nen = [] if khoi in (rn.Tan, rn.Aode) else [rn.DonBien]
    z = rn.MoHinh([*nen, khoi]).fit(X[:4000], y[:4000], np.zeros(4000)).log_odds(X[4000:])
    assert ((z > 0) == y[4000:]).mean() > 0.85


def test_aode_khop_cong_thuc():
    X, y = _gia(500)
    a = rn.Aode().fit(X, y.to_numpy(), np.ones(500))
    v, M = [], X.iloc[:20].to_numpy()
    for c in (1, 0):
        D, tong = X[y == c].to_numpy(), 0
        for i in range(3):
            n = (D[:, i, None] == M[:, i]).sum(0)
            t = (n + 1) / (len(D) + 2)
            for j in {0, 1, 2} - {i}:
                chung = ((D[:, i, None] == M[:, i]) & (D[:, j, None] == M[:, j])).sum(0)
                bien = ((D[:, j, None] == M[:, j]).sum(0) + 1) / (len(D) + 2)
                t = t * (chung + rn.KAPPA * bien) / (n + rn.KAPPA)
            tong = tong + t
        v.append(np.log(tong))
    np.testing.assert_allclose(a.transform(X.iloc[:20])[:, 0], v[0] - v[1], atol=1e-10)


def test_tan_la_cay(dl):
    X, y, _ = dl
    t = rn.Tan().fit(X, y.to_numpy(), np.ones(len(X)))
    assert (t.cha_ == -1).sum() == 1
    for j in range(len(t.cha_)):
        di = set()
        while j >= 0:
            assert j not in di
            di.add(j)
            j = t.cha_[j]


def test_theo_o_phat_lon_la_naive_bayes(dl):
    X, y, n = dl
    a = rn.MoHinhTheoO(10, luoi=(1e5,)).fit(X[:2400], y[:2400], n[:2400])
    b = rn.MoHinh([rn.DonBien], "nhiet_do").fit(X[:2400], y[:2400], n[:2400])
    z, w = a.log_odds(X[2400:]), b.log_odds(X[2400:])
    np.testing.assert_allclose(z - z.mean(), w - w.mean(), atol=1e-3)


def test_em_tim_lai_ty_le():
    g = np.random.default_rng(5)
    y = (g.random(40_000) < 0.35).astype(int)
    z = 2 * (g.normal(size=40_000) + y) - 1 + np.log(0.6 / 0.4)  # N(0,1) và N(1,1) nhân hệ số sai để không hoàn hảo
    z = (z - np.log(0.6 / 0.4)) / 2 + np.log(0.6 / 0.4)  # log tỷ số đúng của hai phân phối chuẩn là x - 1/2
    moi, pi = rn.em_ty_le(z, 0.6)
    assert pi == pytest.approx(0.35, abs=0.02)
    np.testing.assert_allclose(moi - z, moi[0] - z[0])


def test_trong_so_tuoi():
    np.testing.assert_allclose(rn.trong_so_tuoi(np.array([10.0, 110.0]), 100.0), np.array([1, np.exp(-1)]) * 2 / (1 + np.exp(-1)))


def test_chia_roi_nhau_va_phat_trien_khong_co_xac_nhan():
    pt, xn = rr.chia()
    X, _ = split.doc_phan("train")
    assert not set(pt) & set(xn) and len(pt) + len(xn) == len(X) == 31714
    D, _, ngay = rr.doc_phat_trien()
    assert not set(D.index) & set(X.index[xn])
    for cach in rr.CACH_CHAM:
        for hoc, kd in rr.cac_lan(D, _, ngay, cach):
            assert not set(hoc) & set(kd)
            if cach != "5_fold":
                assert ngay.iloc[kd].max() < ngay.iloc[hoc].min()


@pytest.mark.parametrize("ma", ["P30", "O10", "TAN_W", "TUOI180"])
def test_khong_doi_dau_vao_va_tat_dinh(dl, ma):
    X, y, n = (v.iloc[:1200].copy() for v in dl)
    goc = X.copy()
    a, b = (rr.CAU_HINH[ma]().fit(X, y, n).log_odds(X[:50]) for _ in range(2))
    np.testing.assert_array_equal(a, b)
    pd.testing.assert_frame_equal(X, goc)
