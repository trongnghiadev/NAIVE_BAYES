"""Kiểm tra bốn cách cộng (N3) và bảng trường hợp biên của Log-Sum-Exp (N4)."""

import math
from fractions import Fraction

import numpy as np
import pytest

import run_extensions as rx
import summation as sm
from numerical import KIEU_SO


def test_kahan_tinh_tay():
    """Nhật ký ngày 18, float32: 2^24 + 1 + 1. Tuần tự kẹt ở 2^24 vì 2^24 + 1 làm tròn về 2^24; Kahan cho đúng."""
    x = np.array([[2.0 ** 24, 1, 1]], dtype=np.float32)
    assert sm.tuan_tu(x)[0] == 2 ** 24
    assert sm.kahan(x)[0] == sm.fsum(x)[0] == 2 ** 24 + 2


@pytest.mark.parametrize("kieu", KIEU_SO)
@pytest.mark.parametrize("n", [1, 2, 3, 7, 64, 1001])
def test_cac_cach_giu_kieu_va_gan_dung(kieu, n):
    x = np.random.default_rng(n).normal(size=(3, n)).astype(kieu)
    dung = np.array([float(sum(Fraction(v) for v in h)) for h in x.tolist()])
    u = np.finfo(kieu).eps / 2
    for ten, cong in sm.CACH_CONG.items():
        t = cong(x)
        assert t.dtype == kieu and t.shape == (3,), ten
        chan = {"Tuần tự": n, "Cộng cặp": math.log2(n) + 1, "Kahan": 3, "fsum": 1}[ten]  # chặn lý thuyết, nới nhẹ
        assert (np.abs(t.astype(np.float64) - dung) <= chan * u * np.abs(x).sum(axis=1).astype(np.float64) * 1.01).all(), ten


def test_sai_so_khop_phan_so():
    x = np.array([[0.1, 0.2, 0.3], [1e16, 1.0, -1e16]])
    dung = [sum(Fraction(v) for v in h) for h in x.tolist()]
    td, chuan = sm.sai_so(x, sm.tuan_tu(x))
    for i in range(2):
        lech = abs(Fraction(float(sm.tuan_tu(x)[i])) - dung[i])
        assert td[i] == pytest.approx(float(lech / abs(dung[i])), rel=1e-12)
        assert chuan[i] == pytest.approx(float(lech / sum(abs(Fraction(v)) for v in x[i].tolist())), rel=1e-12)


@pytest.mark.parametrize("x", [np.array([[1, 2]]), np.array([1.0]), np.array([[np.inf, 1.0]]), np.empty((1, 0))])
def test_dau_vao_xau(x):
    for cong in sm.CACH_CONG.values():
        with pytest.raises(ValueError):
            cong(x)


# ---------- N4 ----------
@pytest.fixture(scope="module")
def n4():
    return rx.bang_n4().set_index(["truong_hop", "kieu"])


def test_n4_log_sum_exp_huu_han_va_sat_tham_chieu(n4):
    """Sai số tuyệt đối không quá vài đơn vị làm tròn của |kết quả| (hoặc của 1)."""
    for (ten, kieu), d in n4.iterrows():
        if ten == "Một triệu điểm bằng -20":  # cộng một triệu số bằng 1 là chính xác ở cả hai kiểu
            assert d["lech_lse"] < 1e-5
        if np.isfinite(d["tham_chieu"]):
            assert d["lech_lse"] <= 4 * np.finfo(kieu).eps * max(1, abs(d["tham_chieu"])), (ten, kieu)
        else:
            assert d["lse"] == -np.inf and d["log_softmax"] == "ValueError"


def test_n4_cach_truc_tiep_hong(n4):
    for ten in ("Rất âm: -1000, -1000", "Rất dương: 1000, 1000"):
        assert np.isinf(n4.loc[(ten, "float64"), "truc_tiep"])
