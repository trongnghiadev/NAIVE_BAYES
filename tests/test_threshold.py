"""Kiểm tra tìm ngưỡng tau: ví dụ tính tay, đối chiếu vét cạn, quy tắc hòa, trường hợp biên."""

import numpy as np
import pytest
from sklearn.metrics import f1_score

import threshold as th
from calibration import log_p_tu_log_odds
from evaluation import chi_so


def vet_can(p, y):
    """Macro-F1 cao nhất khi thử mọi ngưỡng bằng chính các xác suất, thêm toàn 1 và toàn 0."""
    return max(f1_score(y, p >= t, average="macro", labels=[0, 1], zero_division=0) for t in [0, *np.unique(p), 2])


def test_vi_du_tinh_tay():
    """Nhật ký ngày 16: p = 0,2 0,4 0,6 0,8 với y = 0 1 0 1. Cắt ở 0,3 đoán đúng 3 bài: F1 của
    Popular 4/5, của Unpopular 2/3, Macro-F1 = 11/15. Cắt ở 0,7 cũng 11/15; hai ngưỡng cách 0,5 như nhau
    nên lấy 0,3."""
    tau, m = th.quet_nguong([0.2, 0.4, 0.6, 0.8], [0, 1, 0, 1])
    np.testing.assert_allclose(tau, [0, 0.3, 0.5, 0.7, 1])
    np.testing.assert_allclose(m, [1 / 3, 11 / 15, 1 / 2, 11 / 15, 1 / 3])
    k = th.tim_nguong([0.2, 0.4, 0.6, 0.8], [0, 1, 0, 1])
    assert k.tau == pytest.approx(0.3) and k.macro_f1 == pytest.approx(11 / 15)


@pytest.mark.parametrize("seed", range(30))
def test_khop_vet_can(seed):
    """Dữ liệu nhỏ, nửa số lần có nhiều xác suất trùng nhau."""
    g = np.random.default_rng(seed)
    n = int(g.integers(5, 60))
    p, y = g.random(n), g.integers(0, 2, n)
    p = np.round(p, 1) if seed % 2 else p
    k = th.tim_nguong(p, y)
    assert k.macro_f1 == pytest.approx(vet_can(p, y), abs=1e-12)
    assert f1_score(y, p >= k.tau, average="macro", labels=[0, 1], zero_division=0) == pytest.approx(k.macro_f1, abs=1e-12)


def test_moi_bac_khop_cham_truc_tiep():
    g = np.random.default_rng(1)
    z, y = g.normal(size=400).round(1), g.integers(0, 2, 400)
    lp = log_p_tu_log_odds(z)
    for t, m in zip(*th.quet_nguong(np.exp(lp[:, 1]), y)):
        assert th.chi_so_nguong(y, lp, t)["macro_f1"] == pytest.approx(m, abs=1e-12)


def test_quy_tac_hoa():
    # Chỉ một xác suất, một bài mỗi lớp: toàn 0 và toàn 1 cho cùng 1/3, cách 0,5 như nhau: lấy số nhỏ
    k = th.tim_nguong([0.7, 0.7], [0, 1])
    assert (k.tau, k.macro_f1) == (0.0, pytest.approx(1 / 3))


def test_ca_hai_dau_duoc_xet():
    """Chỉ có một lớp thì đoán toàn lớp đó là tốt nhất."""
    p = np.array([0.3, 0.6, 1.0])
    assert (p >= th.tim_nguong(p, [1, 1, 1]).tau).all()
    assert not (p >= th.tim_nguong(p, [0, 0, 0]).tau).any()  # kể cả khi có xác suất đúng bằng 1


def test_hai_xac_suat_ke_nhau_trong_float64():
    a = 0.6
    b = np.nextafter(a, 1)
    k = th.tim_nguong([a, b], [0, 1])
    assert k.macro_f1 == 1 and a < k.tau <= b


def test_nguong_0_5_trung_chi_so_goc():
    g = np.random.default_rng(2)
    z, y = g.normal(size=500), g.integers(0, 2, 500)
    a, b = chi_so(y, log_p_tu_log_odds(z)), th.chi_so_nguong(y, log_p_tu_log_odds(z), 0.5)
    assert all(a[c] == b[c] for c in a)


@pytest.mark.parametrize("p, y", [([], []), ([0.5, np.nan], [0, 1]), ([0.5, 1.2], [0, 1]), ([0.5], [2])])
def test_dau_vao_xau(p, y):
    with pytest.raises(ValueError):
        th.quet_nguong(p, y)
