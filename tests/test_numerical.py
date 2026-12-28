"""Kiểm tra Log-Sum-Exp, tích trực tiếp và tham chiếu mpmath."""

import warnings

import mpmath
import numpy as np
import pytest
from scipy.special import log_softmax as sp_log_softmax
from scipy.special import logsumexp

import mixed_nb
import naive_bayes
import numerical as nu
import run_mixed_controls

KIEU = [np.float32, np.float64]


# ---------- Tính tay ----------
def test_vi_du_tinh_tay():
    """Nhật ký ngày 11: s = (-1000, -1001). m = -1000, tổng = 1 + e^-1 = 1,367879,
    L = -1000 + 0,313262 = -999,686738; P = 1/1,367879 = 0,731059. Tính thẳng thì 0/0."""
    s = np.array([[-1000.0, -1001.0]])
    assert (np.exp(s) == 0).all()
    assert nu.log_sum_exp(s)[0] == pytest.approx(-999.686738, abs=1e-6)
    np.testing.assert_allclose(np.exp(nu.log_softmax(s)), [[0.731059, 0.268941]], atol=1e-6)


def test_vi_du_tich_tinh_tay():
    """10^-20 nhân ba lần rồi nhân prior 1/2: 5x10^-61, float32 về 0 còn float64 thì không."""
    f = np.full((1, 3, 2), 1e-20)
    pi = np.array([0.5, 0.5])
    assert nu.tich_truc_tiep(pi, f)[0] == pytest.approx([5e-61] * 2, rel=1e-14)
    assert (nu.tich_truc_tiep(pi.astype(np.float32), f.astype(np.float32)) == 0).all()


# ---------- Đối chiếu scipy ----------
@pytest.mark.parametrize("so_lop", [1, 2, 5])
@pytest.mark.parametrize("thang", [1e-3, 1.0, 50.0, 1e4])
def test_khop_scipy(so_lop, thang):
    s = np.random.default_rng(so_lop).normal(size=(500, so_lop)) * thang - 700
    np.testing.assert_allclose(nu.log_sum_exp(s), logsumexp(s, axis=1), rtol=1e-14, atol=1e-13)
    np.testing.assert_allclose(nu.log_softmax(s), sp_log_softmax(s, axis=1), rtol=1e-12, atol=1e-13)


def test_cong_hang_so_khong_doi_xac_suat():
    """softmax(s + a) = softmax(s): cộng 2^20 vào điểm là phép cộng chính xác ở đây."""
    s = np.array([[0.5, -1.25], [3.0, 3.0]])
    np.testing.assert_array_equal(nu.log_softmax(s + 2.0 ** 20), nu.log_softmax(s))


# ---------- Kiểu số ----------
@pytest.mark.parametrize("kieu", KIEU)
def test_giu_kieu_so_o_moi_buoc(kieu):
    g = np.random.default_rng(0)
    f = g.uniform(0.1, 1, (20, 58, 2)).astype(kieu)
    pi = np.array([0.4, 0.6], dtype=kieu)
    q, s = nu.tich_truc_tiep(pi, f), nu.cong_log(np.log(pi), np.log(f))
    for v in (q, nu.chuan_hoa_tich(q), s, nu.log_sum_exp(s), nu.log_softmax(s),
              nu.log_softmax(s, du_phong=[-1.0, -1.0])):
        assert v.dtype == kieu


@pytest.mark.parametrize("ham", [nu.tich_truc_tiep, nu.cong_log])
def test_tu_choi_hai_kieu_khac_nhau(ham):
    """float64 lẫn vào float32 sẽ âm thầm nâng kiểu, nên phải báo lỗi."""
    with pytest.raises(TypeError, match="cùng kiểu"):
        ham(np.array([0.5, 0.5]), np.ones((1, 3, 2), dtype=np.float32))
    with pytest.raises(TypeError, match="cùng kiểu"):
        ham(np.array([1, 1]), np.ones((1, 3, 2), dtype=int))


def test_float32_that_su_tinh_bang_float32():
    """1 + 2^-30 không biểu diễn được ở float32: tổng phải đúng bằng 1, ở float64 thì lớn hơn 1."""
    f = np.array([1.0, 2.0 ** -30]).reshape(1, 2, 1)
    assert nu.cong_log(np.zeros(1), f)[0, 0] > 1
    assert nu.cong_log(np.zeros(1, np.float32), f.astype(np.float32))[0, 0] == 1


@pytest.mark.parametrize("kieu, so_mu", [(np.float64, 1075), (np.float32, 150)])
def test_muc_ve_khong(kieu, so_mu):
    """2^-(so_mu - 1) còn biểu diễn được; 2^-so_mu bị làm tròn về 0."""
    assert nu.log_nho_nhat(kieu) == pytest.approx(-so_mu * np.log(2), rel=1e-15)
    nua = np.full((1, so_mu, 1), 0.5, dtype=kieu)
    mot = np.ones(1, dtype=kieu)
    assert nu.tich_truc_tiep(mot, nua[:, 1:])[0, 0] > 0
    assert nu.tich_truc_tiep(mot, nua)[0, 0] == 0


# ---------- Trường hợp biên ----------
def test_mot_diem_am_vo_cuc():
    np.testing.assert_array_equal(nu.log_softmax([[-np.inf, -5000.0]]), [[-np.inf, 0.0]])
    assert nu.log_sum_exp([[-np.inf, -5000.0]])[0] == -5000


def test_moi_diem_am_vo_cuc():
    """LSE của các số 0 là -inf; hậu nghiệm thì không xác định: báo lỗi, hoặc dùng prior kèm cảnh báo."""
    s = np.array([[-np.inf, -np.inf], [-3.0, -4.0]])
    assert nu.log_sum_exp(s)[0] == -np.inf
    with pytest.raises(ValueError, match="1 mẫu có mọi điểm log bằng -inf"):
        nu.log_softmax(s)
    prior = np.log([0.25, 0.75])
    with pytest.warns(RuntimeWarning, match="tiên nghiệm"):
        ra = nu.log_softmax(s, du_phong=prior)
    np.testing.assert_array_equal(ra[0], prior)
    np.testing.assert_array_equal(ra[1:], nu.log_softmax(s[1:]))


def test_co_du_phong_ma_khong_can_thi_khong_canh_bao():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        nu.log_softmax([[-1.0, -np.inf]], du_phong=[-1.0, -1.0])


@pytest.mark.parametrize("s", [[[np.nan, 0]], [[np.inf, 0]], [1.0, 2.0], np.empty((3, 0))])
@pytest.mark.parametrize("ham", [nu.log_sum_exp, nu.log_softmax])
def test_diem_khong_hop_le(ham, s):
    with pytest.raises(ValueError):
        ham(s)


def test_ca_hai_tich_bang_khong_cho_nan():
    assert np.isnan(nu.chuan_hoa_tich(np.zeros((1, 2)))).all()


# ---------- Tham chiếu ----------
def test_mpmath_khop_log_softmax():
    g = np.random.default_rng(1)
    f = g.uniform(1e-6, 1, (30, 58, 2))
    lp = np.log([0.3, 0.7])
    log_p, p = nu.log_softmax_mpmath(nu.diem_mpmath(lp, np.log(f)))
    ta = nu.log_softmax(nu.cong_log(lp, np.log(f)))
    np.testing.assert_allclose(ta, log_p, atol=1e-11)
    np.testing.assert_allclose(p.sum(axis=1), 1, atol=1e-15)


def test_mpmath_khong_underflow():
    """e^-5000 bằng 0 ở float64 nhưng mpmath giữ được tỷ số e^-1 giữa hai lớp."""
    s = nu.diem_mpmath([0.0, 0.0], np.array([[[-5000.0, -5001.0]]]))
    assert isinstance(s[0, 0], mpmath.mpf)
    assert nu.log_softmax_mpmath(s)[1][0, 0] == pytest.approx(1 / (1 + np.exp(-1)), abs=1e-15)


# ---------- Một nơi duy nhất ----------
@pytest.mark.parametrize("module", [naive_bayes, mixed_nb, run_mixed_controls])
def test_moi_mo_hinh_dung_chung_log_softmax(module):
    assert module.log_softmax is nu.log_softmax
