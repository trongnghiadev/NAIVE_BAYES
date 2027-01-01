"""report/30: nhiều ngưỡng, mô hình vùng và cơ chế chưa chắc."""

import numpy as np
import pandas as pd
import pytest

import data_nb as dn
import research_nb as rn
import run_research_abstain as ab


@pytest.fixture(scope="module")
def gia():
    g = np.random.default_rng(5)
    n = 3000
    X = pd.DataFrame(g.normal(size=(n, 4)), columns=["kw_avg_avg", "num_imgs", "LDA_00", "num_hrefs"], index=np.arange(n) * 2)
    sh = pd.Series(np.round(1400 * np.exp(0.8 * X["kw_avg_avg"] + g.normal(size=n))), index=X.index)
    return X, (sh >= 1400).astype(int), pd.Series(np.arange(n, 0, -1.0), index=X.index), sh


def test_muc_dat_ty_le_va_khong_doi_khi_doi_dau():
    z = np.random.default_rng(0).normal(size=5000)
    for q in (0.8, 0.5):
        m = ab.muc_tu_choi(z, q)
        assert abs((ab.do_chac(z) >= m).mean() - q) < 1e-3 and m == ab.muc_tu_choi(-z, q)
    np.testing.assert_allclose(ab.do_chac(z), np.abs(1 / (1 + np.exp(-z)) - 0.5), atol=1e-12)


def test_muc_theo_ky_chi_dung_qua_khu():
    g = pd.DataFrame({"ngay": [100.0, 90, 50, 40, 10], "z": [1.0, 2, 3, 4, 50]})
    cham = pd.DataFrame({"lan": [0, 1, 1], "ngay": [100.0, 45, 30], "z": [0.0, 0, 0]})
    m = ab.muc_theo_ky(g, cham, 0.5)
    assert np.isnan(m[0]) and m[1] == m[2] == ab.muc_tu_choi([1.0, 2, 3], 0.5)


def test_nhieu_nguong_va_vung_khong_can_shares_cua_bai_cham(gia):
    X, y, ngay, sh = gia
    hoc, cham = X.index[:2400], X.index[2400:]
    for tao in (lambda s: dn.NBNhieuNguong(rn.DonBien, s, (1000, 1400, 2000)),
                lambda s: dn.ChungVaVung(lambda: dn.NBChonBien(rn.DonBien), lambda: dn.ChiVung(lambda: dn.NBChonBien(rn.DonBien), s))):
        z = tao(sh.loc[hoc]).fit(X.loc[hoc], y.loc[hoc], ngay.loc[hoc]).log_odds(X.loc[cham])
        assert np.isfinite(z).all() and np.corrcoef(z, X.loc[cham, "kw_avg_avg"])[0, 1] > 0.8


def test_chi_vung_chi_hoc_bai_trong_vung(gia):
    X, y, ngay, sh = gia
    thay = []

    class Gia:
        def fit(self, X, y, ngay):
            thay.extend(X.index)
            return self

    dn.ChiVung(Gia, sh).fit(X, y, ngay)
    assert sh.loc[thay].between(1000, 1999).all() and len(thay) == ((sh >= 1000) & (sh < 2000)).sum()


def test_khoang_hieu_bao_gia_tri_dung():
    g = np.random.default_rng(1)
    t = g.random(4000) < 0.5
    dung = (g.random(4000) < np.where(t, 0.8, 0.6)).astype(float)
    lo, hi = ab.khoang_hieu(dung, t, np.arange(4000), g, 999)
    assert lo < dung[t].mean() - dung.mean() < hi and lo > 0
