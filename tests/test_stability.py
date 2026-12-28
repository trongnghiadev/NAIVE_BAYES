"""Kiểm tra các phép đo ổn định số N1, N2."""

import mpmath
import numpy as np
import pandas as pd
import pytest
from scipy.stats import norm

import numerical as nu
import run_stability as rs
import split


@pytest.fixture(scope="module")
def fold_1():
    """{mã: (quy trình đã fit, ThuaSo trên phần kiểm định, X kiểm định)} của fold 1."""
    X, y = split.doc_phan("train")
    hoc, kd = split.doc_fold()[0]
    ra = {}
    for ma, tao in rs.MO_HINH.items():
        m = tao().fit(X.iloc[hoc], y.iloc[hoc])
        ra[ma] = m, rs.ThuaSo(m, X.iloc[kd], y.iloc[hoc]), X.iloc[kd]
    return ra


# ---------- Thừa số ----------
@pytest.mark.parametrize("ma", list(rs.MO_HINH))
def test_thua_so_ghep_lai_dung_mo_hinh(fold_1, ma):
    """Hai cách phải dùng đúng thừa số của mô hình: cộng log lại phải ra xác suất của mô hình."""
    m, t, K = fold_1[ma]
    lp = nu.log_softmax(nu.cong_log(np.log(t.tien_nghiem), t.log_f))
    np.testing.assert_allclose(lp, m.log_xac_suat(K), rtol=1e-10, atol=1e-10)
    f = np.log(t.f, where=t.f > 0, out=t.log_f.copy())
    chuan = t.log_f > -700  # mật độ dưới chuẩn (dưới 1e-308) mất bớt chữ số có nghĩa
    np.testing.assert_allclose(f[chuan], t.log_f[chuan], rtol=1e-12, atol=1e-12)


def test_mat_do_khop_scipy_va_mpmath():
    g = np.random.default_rng(0)
    X, mu, v = g.normal(size=(6, 4)), g.normal(size=(2, 4)), g.uniform(0.1, 3, (2, 4))
    f, log_f = rs.thua_so_chuan(X, mu, v)
    dung = norm.logpdf(X[:, :, None], mu.T, np.sqrt(v.T))
    np.testing.assert_allclose(log_f, dung, rtol=1e-13)
    np.testing.assert_allclose(f, np.exp(dung), rtol=1e-13)
    np.testing.assert_allclose(rs.log_chuan_mpmath(X, mu, v).astype(float), dung, rtol=1e-13)


def test_diem_mpmath_cua_mo_hinh(fold_1):
    """Tham chiếu tính từ tham số gốc khớp điểm log float64 đến sai số làm tròn."""
    for ma in ("M3", "M6_10"):
        t = fold_1[ma][1]
        s = t.diem_mpmath(np.arange(5))
        assert isinstance(s[0, 0], mpmath.mpf)
        ta = nu.cong_log(np.log(t.tien_nghiem), t.log_f[:5])
        np.testing.assert_allclose(s.astype(float), ta, rtol=1e-13)


# ---------- Đếm underflow ----------
def test_dem_underflow_vi_du_tay():
    """4 bài: một bài bình thường, hai bài mất một lớp, một bài mất cả hai (NaN)."""
    d = rs.dem_underflow(np.array([[1e-3, 1e-4], [0, 1e-9], [1e-9, 0], [0, 0]]))
    assert d == {"ty_le_it_nhat_mot_lop": 0.75, "ty_le_ca_hai_lop": 0.25,
                 "ty_le_it_nhat_mot_lop_0_hoac_duoi_chuan": 0.75,
                 "so_bai_nan_sau_chuan_hoa": 1, "so_bai_inf": 0}


@pytest.mark.parametrize("kieu, chuan_nho_nhat", [(np.float32, 2.0 ** -126), (np.float64, 2.0 ** -1022)])
def test_tich_chuan_o_ranh_gioi(kieu, chuan_nho_nhat):
    """Đúng số chuẩn nhỏ nhất thì còn chuẩn; một nửa của nó là dưới chuẩn dù khác 0; 0 cũng không chuẩn."""
    q = np.array([[chuan_nho_nhat, 1], [chuan_nho_nhat / 2, 1], [1, 0]], dtype=kieu)
    assert q[1, 0] > 0
    np.testing.assert_array_equal(rs.tich_chuan(q), [True, False, False])
    d = rs.dem_underflow(q)
    assert d["ty_le_it_nhat_mot_lop"] == pytest.approx(1 / 3)
    assert d["ty_le_it_nhat_mot_lop_0_hoac_duoi_chuan"] == pytest.approx(2 / 3)


def test_so_voi_tham_chieu_dem_rieng_nan():
    q = np.array([[0.0, 0.0], [0.2, 0.6]])
    lp = np.log([[0.75, 0.25], [0.25, 0.75]])
    d = rs.so_voi_tham_chieu(q, lp, lp, np.exp(lp))
    assert d["tich_truc_tiep"]["so_bai_nan"] == 1
    assert d["tich_truc_tiep"]["sai_so_p_lon_nhat"] < 1e-15
    assert d["tich_truc_tiep"]["ty_le_nhan_bat_dong"] == 0.5  # bài NaN nhận Popular, nhãn đúng là 0
    assert d["log_sum_exp"]["ty_le_nhan_bat_dong"] == 0


@pytest.mark.parametrize("ma, so_64, so_32", [("M1", 0.1734, 100), ("M3", 0, 4.4301), ("M6_10", 0, 0.3153)])
def test_ty_le_underflow_khop_so_tham_do(fold_1, ma, so_64, so_32):
    t = fold_1[ma][1]
    for kieu, so in ((np.float64, so_64), (np.float32, so_32)):
        q, lp = rs.hai_cach(t.tien_nghiem, t.f, t.log_f, kieu)
        assert 100 * rs.dem_underflow(q)["ty_le_it_nhat_mot_lop"] == pytest.approx(so, abs=1e-4)
        assert np.isfinite(lp).all()  # Log-Sum-Exp không mất bài nào ở cả hai kiểu số


# ---------- N2 ----------
def test_ky_vong_khop_mo_phong_truc_tiep():
    """Kỳ vọng tính từ khi-bình-phương; mô phỏng ở đây chỉ cộng log, không nhân tích."""
    d, n, g = 70, 200_000, np.random.default_rng(7)
    muc = nu.log_nho_nhat(np.float32)
    hang = np.log(0.5) - d / 2 * np.log(2 * np.pi)
    for lop_dung, lech in ((True, 0), (False, rs.KHOANG_CACH)):
        z = g.normal(size=(n, d))
        z[:, 0] += lech  # tổng bình phương chỉ phụ thuộc độ dài véc-tơ dịch, không phụ thuộc hướng
        ty_le = np.mean(hang - (z ** 2).sum(axis=1) / 2 <= muc)
        assert ty_le == pytest.approx(rs.ky_vong(d, np.float32, lop_dung), abs=5 * np.sqrt(0.25 / n))


def test_n2_tai_lap_va_khop_ky_vong():
    a = rs.n2((58, 72), 3, 1000, 20)
    b = rs.n2((58, 72), 3, 1000, 20)
    for ten in a:
        pd.testing.assert_frame_equal(a[ten], b[ten])
    u = a["n2_underflow"].set_index(["d", "kieu_so"])
    p = u.loc[(72, "float32"), "ky_vong_lop_dung"]
    assert u.loc[(72, "float32"), "ty_le_lop_dung_bang_0"] == pytest.approx(p, abs=5 * np.sqrt(p * (1 - p) / 3000))
    assert u.loc[(72, "float64"), "ty_le_it_nhat_mot_lop"] == 0


# ---------- File đã lưu ----------
def test_ket_qua_da_luu_con_dung(fold_1):
    b = pd.read_csv(rs.THU_MUC_KET_QUA / "n1_underflow.csv").query("pham_vi == 'fold_1'")
    for d in b.itertuples():
        t = fold_1[d.mo_hinh][1]
        q, _ = rs.hai_cach(t.tien_nghiem, t.f, t.log_f, np.dtype(d.kieu_so).type)
        r = rs.dem_underflow(q)
        assert d.ty_le_it_nhat_mot_lop == pytest.approx(r["ty_le_it_nhat_mot_lop"], abs=1e-6)
        assert d.ty_le_ca_hai_lop == pytest.approx(r["ty_le_ca_hai_lop"], abs=1e-6)
        ten = "ty_le_it_nhat_mot_lop_0_hoac_duoi_chuan"
        assert getattr(d, ten) == pytest.approx(r[ten], abs=1e-6)


def test_nhan_chi_doi_khi_tich_bang_0_hoac_duoi_chuan():
    """Bài M6 10 khoảng ở float32 đổi nhãn dù không tích nào bằng 0; loại cả dưới chuẩn thì không còn bài nào."""
    b = pd.read_csv(rs.THU_MUC_KET_QUA / "n1_nhan.csv").query("cach == 'tich_truc_tiep'")
    assert (b["nhan_khac_lse_float64_khi_tich_chuan"] == 0).all()
    assert b.set_index(["mo_hinh", "kieu_so"]).loc[("M6_10", "float32"), "nhan_khac_lse_float64_khi_co_quyet_dinh"] == 3
    c = pd.read_csv(rs.THU_MUC_KET_QUA / "n1_ba_truong_hop.csv").set_index(["mo_hinh", "kieu_so"])
    assert c.loc[("M6_10", "float32"), "tich_bang_0_hoac_duoi_chuan"] == 26226
