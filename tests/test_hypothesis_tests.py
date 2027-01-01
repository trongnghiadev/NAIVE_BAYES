"""Kiểm tra hoán vị theo cặp, Holm, bootstrap theo cặp và theo khối ngày."""

import time
from itertools import product

import numpy as np
import pytest
from sklearn.metrics import f1_score

import hypothesis_tests as ht


@pytest.fixture
def rng():
    return np.random.default_rng(0)


def macro(y, n):
    return f1_score(y, n, average="macro", labels=[0, 1], zero_division=0)


# ---------- Hoán vị ----------
def test_hai_mo_hinh_giong_het_cho_p_bang_1(rng):
    y, nhan, mat = rng.integers(0, 2, 200), rng.integers(0, 2, 200), rng.random(200)
    assert ht.hoan_vi_macro_f1(y, nhan, nhan, 999, rng) == (0.0, 1.0)
    assert ht.hoan_vi_trung_binh(mat, mat, 999, rng) == (0.0, 1.0)


def test_p_trung_binh_khop_liet_ke_het(rng):
    """8 bài: 2^8 cách đổi dấu, p đúng tính được bằng cách liệt kê."""
    a, b = rng.random(8), rng.random(8) + 0.3
    d = b - a
    dung = np.mean([abs(np.dot(s, d)) >= abs(d.sum()) - 1e-12 for s in product((1, -1), repeat=8)])
    hieu, p = ht.hoan_vi_trung_binh(a, b, 40_000, rng)
    assert hieu == pytest.approx(d.mean()) and p == pytest.approx(dung, abs=0.01)


def test_p_macro_f1_khop_liet_ke_het(rng):
    """Đổi chỗ từng bài một cách tường minh phải cho cùng p với cách sinh số nhị thức."""
    y = np.array([1, 1, 1, 1, 1, 0, 0, 0, 0, 1])
    a = np.array([0, 0, 1, 0, 1, 1, 0, 0, 1, 1])
    b = np.array([1, 1, 1, 0, 1, 0, 0, 1, 0, 1])
    quan_sat = macro(y, b) - macro(y, a)
    dem = [abs(macro(y, np.where(s, a, b)) - macro(y, np.where(s, b, a))) >= abs(quan_sat) - 1e-12
           for s in product((True, False), repeat=10)]
    hieu, p = ht.hoan_vi_macro_f1(y, a, b, 40_000, rng)
    assert hieu == pytest.approx(quan_sat) and p == pytest.approx(np.mean(dem), abs=0.01)


def test_doi_vai_tro_a_b_chi_doi_dau(rng):
    y, a, b = rng.integers(0, 2, 300), rng.integers(0, 2, 300), rng.integers(0, 2, 300)
    h1, _ = ht.hoan_vi_macro_f1(y, a, b, 99, rng)
    h2, _ = ht.hoan_vi_macro_f1(y, b, a, 99, rng)
    assert h1 == pytest.approx(-h2, abs=1e-15)


def test_p_khong_bao_gio_bang_0(rng):
    y = rng.integers(0, 2, 500)
    assert ht.hoan_vi_macro_f1(y, 1 - y, y, 999, rng)[1] == ht.hoan_vi_trung_binh(np.ones(500), np.zeros(500), 999, rng)[1] == 1 / 1000


def test_10000_lan_duoi_mot_phut(rng):
    n = 7929
    y, a, b = rng.integers(0, 2, n), rng.integers(0, 2, n), rng.integers(0, 2, n)
    t0 = time.perf_counter()
    ht.hoan_vi_macro_f1(y, a, b, 10_000, rng)
    ht.hoan_vi_trung_binh(rng.random(n), rng.random(n), 10_000, rng)
    assert time.perf_counter() - t0 < 60


def test_muc_sai_loai_1(rng):
    """Khi hai mô hình ngang nhau, tỷ lệ bác bỏ ở mức 5% nằm trong 3 sai số chuẩn (bản ngắn)."""
    for v in ht.mo_phong_loai_1(400, 500, 199, 0.05, rng).values():
        assert abs(v - 0.05) <= 3 * np.sqrt(0.05 * 0.95 / 400)


def test_mat_mat_vo_han_bi_tu_choi(rng):
    with pytest.raises(ValueError):
        ht.hoan_vi_trung_binh([np.inf, 1], [0, 1], 9, rng)


# ---------- Holm ----------
def test_holm_tinh_tay():
    """Nhật ký ngày 19: p = 0,01 0,04 0,03 0,005 nhân 3, 1, 2, 4 rồi giữ không giảm: 0,03 0,06 0,06 0,02."""
    np.testing.assert_allclose(ht.holm([0.01, 0.04, 0.03, 0.005]), [0.03, 0.06, 0.06, 0.02])
    np.testing.assert_allclose(ht.holm([0.5, 0.9]), [1, 1])
    np.testing.assert_allclose(ht.holm([0.02]), [0.02])


# ---------- Bootstrap ----------
def test_chi_so_tu_tong_khop_cham_truc_tiep(rng):
    y, z = rng.integers(0, 2, 400), rng.normal(size=400)
    lp1, lp0 = -np.logaddexp(0, -z), -np.logaddexp(0, z)
    c = ht.chi_so_tu_tong(ht.thanh_phan(y, z >= 0, lp1, lp0).sum(axis=0))
    assert c["macro_f1"] == pytest.approx(macro(y, z >= 0))
    assert c["log_loss"] == pytest.approx(-np.where(y == 1, lp1, lp0).mean())
    assert c["brier"] == pytest.approx(((np.exp(lp1) - y) ** 2).mean()) and c["accuracy"] == pytest.approx(((z >= 0) == y).mean())


def test_bootstrap_theo_cap_dung_chung_lan_rut(rng):
    y, z = rng.integers(0, 2, 300), rng.normal(size=300)
    t = ht.thanh_phan(y, z >= 0, -np.logaddexp(0, -z), -np.logaddexp(0, z))
    a, b = ht.bootstrap([t, t], 200, rng)
    np.testing.assert_array_equal(a["macro_f1"], b["macro_f1"])


def test_bootstrap_do_lech_chuan_accuracy(rng):
    """Độ lệch chuẩn bootstrap của tỷ lệ phải gần căn(p(1-p)/n)."""
    y, nhan = np.ones(1000, int), (rng.random(1000) < 0.7).astype(int)
    v = ht.bootstrap([ht.thanh_phan(y, nhan, np.zeros(1000), np.zeros(1000))], 4000, rng)[0]["accuracy"]
    p = nhan.mean()
    assert v.std() == pytest.approx(np.sqrt(p * (1 - p) / 1000), rel=0.06) and v.mean() == pytest.approx(p, abs=2e-3)


def test_bootstrap_khoi_ngay_rong_hon_khi_bai_trong_ngay_giong_nhau(rng):
    """50 ngày, 20 bài mỗi ngày cùng đúng hoặc cùng sai: cỡ mẫu thực là 50 nên khoảng rộng hơn khoảng căn(20) lần."""
    ngay = np.repeat(np.arange(50), 20)
    dung = np.repeat(rng.integers(0, 2, 50), 20)
    t = ht.thanh_phan(np.ones(1000, int), dung, np.zeros(1000), np.zeros(1000))
    theo_bai, theo_ngay = (ht.bootstrap([t], 2000, rng, k)[0]["accuracy"].std() for k in (None, ngay))
    assert theo_ngay / theo_bai == pytest.approx(np.sqrt(20), rel=0.12)


def test_khoang_tin_cay():
    assert ht.khoang_tin_cay(np.arange(1001) / 1000) == pytest.approx((0.025, 0.975))
