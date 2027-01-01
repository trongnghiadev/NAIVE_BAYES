"""report/31: hàng xóm và Naive Bayes địa phương."""

import numpy as np
import pandas as pd
import pytest

import data_nb as dn
import local_nb as ln
import research_nb as rn


@pytest.fixture(scope="module")
def gia():
    g = np.random.default_rng(8)
    X = pd.DataFrame(g.normal(size=(2400, 5)), columns=["kw_avg_avg", "num_imgs", "LDA_00", "LDA_01", "num_hrefs"], index=np.arange(2400) * 3)
    u = np.where(X["LDA_00"] > 0, 1.5, -1.5) * X["num_imgs"] + 0.5 * X["kw_avg_avg"]  # chiều tác động đổi theo vùng
    sh = pd.Series(np.round(1400 * np.exp(u + g.normal(size=2400) * 0.5)) + 1, index=X.index)
    return X, (sh >= 1400).astype(int), pd.Series(np.arange(2400, 0, -1.0), index=X.index), sh


def test_hang_xom_gan_nhat_trung_tim_vet_can(gia):
    X = gia[0]
    g = ln.KhongGian().fit(X.iloc[:600])
    vt, kc = g.gan(X.iloc[600:620], 7, lo=6)
    D = ((g.chuyen(X.iloc[600:620])[:, None] - g.A_[None]) ** 2).sum(-1)
    assert all(set(a) == set(np.argsort(b)[:7]) for a, b in zip(vt, D))
    np.testing.assert_allclose(kc, np.take_along_axis(D, vt, 1), atol=1e-4)
    tu = g.gan(X.iloc[:600], 5, True)[0]
    assert not (tu == np.arange(600)[:, None]).any()


def test_bien_hang_xom_khong_dung_nhan_cua_chinh_bai(gia):
    X, y, _, sh = gia
    k, v = ln.HangXom(sh, (20,)).fit(X, y.to_numpy(), np.ones(len(y))), y.to_numpy().copy()
    v[10] = 1 - v[10]
    sh2 = sh.copy()
    sh2.iloc[10] = 99999
    k2 = ln.HangXom(sh2, (20,)).fit(X, v, np.ones(len(y)))
    np.testing.assert_array_equal(k._bien(X, True)[10], k2._bien(X, True)[10])


def test_dia_phuong_voi_moi_bai_va_trong_so_bang_nhau_la_naive_bayes(gia, monkeypatch):
    """Mọi khoảng cách bằng 0 thì trọng số bằng 1; k = n và kappa = 0 cho đúng bảng tần suất thường."""
    X, y, _, _ = gia
    monkeypatch.setattr(ln.KhongGian, "gan", lambda s, X, k: (np.tile(np.arange(k), (len(X), 1)), np.zeros((len(X), k), dtype=np.float32)))
    m = ln.DemDiaPhuong(len(y), 5, 0.0).fit(X, y)
    M, v = m.M_, y.to_numpy()
    z = np.log(v.mean() / (1 - v.mean())) + sum(np.log([(M[v == 1, j] == b).mean() / (M[v == 0, j] == b).mean() for b in range(5)])[M[:50, j]] for j in range(5))
    np.testing.assert_allclose(m.log_odds(X.iloc[:50]), z, rtol=1e-4)


def test_dia_phuong_hon_nb_thuong_khi_chieu_tac_dong_doi_theo_vung(gia):
    from sklearn.metrics import roc_auc_score
    X, y, ngay, sh = gia
    h, c = slice(0, 1800), slice(1800, None)
    nen = lambda: dn.NBChonBien(rn.DonBien)  # noqa: E731
    a = nen().fit(X[h], y[h], ngay[h]).log_odds(X[c])
    d = ln.DemDiaPhuong(200).fit(X[h], y[h]).log_odds(X[c])
    assert roc_auc_score(y[c], d) > roc_auc_score(y[c], a) + 0.1
    for kem in (False, True):
        assert np.isfinite(ln.NBDiaPhuong(nen, 200, kem).fit(X[h], y[h], ngay[h]).log_odds(X[c])).all()


def test_gia_tri_khop_tinh_tay_va_gia_tri_moi_ve_khoang():
    X = pd.DataFrame({"kw_max_min": np.repeat([1.0, 2, 3, 4], [40, 60, 50, 50])})
    y = np.concatenate([np.repeat([1, 0], [30, 10]), np.repeat([1, 0], [15, 45]), np.tile([0, 1], 50)])
    g = ln.GiaTri(10, 2).fit(X, y, np.ones(200))
    cat, p = g.bang_[0][:2]
    q = p[np.searchsorted(cat, 1.0, "right")]
    r = (30 + 10 * q) / 50
    lo = lambda u: np.log(u / (1 - u))  # noqa: E731
    z = g.transform(pd.DataFrame({"kw_max_min": [1.0, 1.5]}))[:, 0]
    np.testing.assert_allclose(z, [lo(r) - lo(y.mean()), lo(q) - lo(y.mean())])
    assert list(g.so_lan(pd.DataFrame({"kw_max_min": [1.0, 1.5]}))[:, 0]) == [40, 0]


def test_tong_hop_chay_va_khong_kem_mo_hinh_don(gia):
    X, y, ngay, _ = gia
    nen = lambda: dn.NBChonBien(rn.DonBien)  # noqa: E731
    m = ln.TongHop(nen, lambda: ln.NBDiaPhuong(nen, 200)).fit(X, y, ngay)
    ll = lambda z: (np.logaddexp(0, z) - y * z).mean()  # noqa: E731
    assert ll(np.column_stack([k.z_ngoai_ for k in m.m_]) @ m.w_ + m.b_) <= min(ll(k.z_ngoai_) for k in m.m_) + 1e-6
