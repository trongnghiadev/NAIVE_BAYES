"""Kiểm tra Grid Search, Golden Section, Brent có chặn và quy trình lưới rồi tinh chỉnh."""

import math

import numpy as np
import pytest
from scipy.optimize import minimize_scalar

import optimization as op

PHUONG_PHAP = [op.khoang_vang, op.brent_co_chan]


def hai_day(x):
    """Cực tiểu địa phương quanh x = 2 (f khoảng 0,3), toàn cục quanh x = -2 (f khoảng -0,3)."""
    return (x ** 2 - 4) ** 2 / 16 + 0.15 * x


# ---------- Tính tay: Golden Section 3 bước ----------
def test_golden_chay_tay_3_buoc():
    """Nhật ký ngày 13, (x - 2)^2 trên [0, 5]: hai điểm đầu 1,909830 và 3,090170, rồi mỗi bước thêm
    một điểm: 1,180340; 2,360680; 1,631190. Khoảng còn lại dài 5 g^3 = 1,180340."""
    k = op.khoang_vang(lambda x: (x - 2) ** 2, 0, 5, xatol=1.2)
    np.testing.assert_allclose([x for x, _ in k.vet], [1.909830, 3.090170, 1.180340, 2.360680, 1.631190], atol=1e-6)
    np.testing.assert_allclose([f for _, f in k.vet], [0.008131, 1.188471, 0.671843, 0.130090, 0.136021], atol=1e-6)
    assert k.so_lan_goi == 5 and k.x == pytest.approx(1.909830, abs=1e-6)
    assert 5 * op.TY_LE_VANG ** 3 == pytest.approx(1.180340, abs=1e-6)


@pytest.mark.parametrize("dai, xatol", [(1, 1e-3), (5, 1e-4), (9, 1e-2)])
def test_golden_so_lan_goi_theo_cong_thuc(dai, xatol):
    """2 lần đầu, rồi 1 lần mỗi bước; số bước là ceil(ln(xatol/dài) / ln g). Khoảng 1, 10^-3: 17."""
    k = op.khoang_vang(lambda x: abs(x - 0.3), 0, dai, xatol)
    assert k.so_lan_goi == 2 + math.ceil(math.log(xatol / dai) / math.log(op.TY_LE_VANG))
    if (dai, xatol) == (1, 1e-3):
        assert k.so_lan_goi == 17


# ---------- Hàm đơn đỉnh đã biết nghiệm ----------
DON_DINH = [(lambda x: (x - 2) ** 2, 0, 5, 2), (lambda x: x ** 4 - 3 * x, 0, 3, 0.75 ** (1 / 3)),
            (math.cosh, -1, 2, 0), (lambda x: abs(x - 1.3), 0, 4, 1.3),
            (lambda x: x - math.log(x), 0.1, 8, 1), (lambda x: -math.exp(-((x - 3) * 5) ** 2), 2, 4.5, 3)]


@pytest.mark.parametrize("pp", PHUONG_PHAP)
@pytest.mark.parametrize("ham, a, b, nghiem", DON_DINH)
@pytest.mark.parametrize("xatol", [1e-2, 1e-3, 1e-6])
def test_dung_nghiem_trong_dung_sai(pp, ham, a, b, nghiem, xatol):
    k = pp(ham, a, b, xatol)
    assert abs(k.x - nghiem) <= xatol
    assert k.trang_thai == op.TRONG_KHOANG
    assert k.f == ham(k.x) == min(f for _, f in k.vet)


def test_brent_it_lan_goi_hon_golden_voi_ham_tron():
    """Với parabol, bước nội suy đi thẳng tới đỉnh."""
    ham = lambda x: (x - 2) ** 2  # noqa: E731
    assert op.brent_co_chan(ham, 0, 5).so_lan_goi < op.khoang_vang(ham, 0, 5).so_lan_goi / 2


# ---------- Đối chiếu scipy ----------
@pytest.mark.parametrize("xatol", [1e-1, 1e-3, 1e-5, 1e-8])
@pytest.mark.parametrize("ham, a, b", [c[:3] for c in DON_DINH] + [
    (hai_day, -4, 4), (hai_day, -3, 5), (lambda x: x, 1, 2), (lambda x: -x, 1, 2),
    (lambda x: math.sin(5 * x) + 0.1 * x, -3, 3), (lambda x: 1.0, 0, 1), (lambda x: round(x, 1) ** 2, -1, 3)])
def test_brent_khop_scipy(ham, a, b, xatol):
    """Cùng thuật toán nên số lần gọi và mọi điểm thử phải trùng, không chỉ nghiệm cuối. Cho phép lệch
    10^-7: scipy dùng epsilon máy làm tròn thành 2,2e-16 nên bước tối thiểu khác khoảng 10^-10, và
    đỉnh parabol khuếch đại sai số làm tròn khi các giá trị hàm gần bằng nhau."""
    vet = []
    sp = minimize_scalar(lambda x: vet.append(x) or ham(x), bounds=(a, b), method="bounded",
                         options={"xatol": xatol, "maxiter": 100})
    ta = op.brent_co_chan(ham, a, b, xatol)
    assert ta.so_lan_goi == sp.nfev
    np.testing.assert_allclose([x for x, _ in ta.vet], vet, rtol=0, atol=1e-7)
    assert ta.f == pytest.approx(sp.fun, abs=1e-7)


# ---------- Trạng thái ----------
@pytest.mark.parametrize("pp", PHUONG_PHAP)
@pytest.mark.parametrize("ham, dau", [(lambda x: x, 1), (lambda x: -x, 2)])
def test_ham_don_dieu_bao_sat_bien(pp, ham, dau):
    k = pp(ham, 1, 2)
    assert k.trang_thai == op.SAT_BIEN and k.x == pytest.approx(dau, abs=1e-3)


@pytest.mark.parametrize("pp", PHUONG_PHAP)
def test_het_so_lan_lap(pp):
    k = pp(lambda x: (x - 2) ** 2, 0, 5, 1e-9, 3)
    assert k.trang_thai == op.HET_LAP and k.so_lan_goi <= 5


@pytest.mark.parametrize("pp", PHUONG_PHAP)
def test_nhieu_cuc_tri_khong_tu_nhan_toan_cuc(pp):
    """Trên [-3, 5] cả hai phương pháp rơi vào đáy x = 2 dù đáy x = -2 thấp hơn; kết quả chỉ được
    ghi là cực tiểu trong khoảng. Khảo sát lưới trước thì tìm được cả hai đáy."""
    k = pp(hai_day, -3, 5)
    assert k.x > 0 and hai_day(-2) < k.f
    assert "toàn cục" not in k.trang_thai
    q = op.luoi_roi_tinh_chinh(hai_day, np.arange(-4, 4.1, 0.5), pp)
    assert [c[0] > 0 for c in q.cuc_tieu] == [False, True]  # xếp từ thấp đến cao
    assert len(q.tinh_chinh) == 2 and q.x < 0 and q.f < k.f and q.trang_thai == op.TRONG_KHOANG


# ---------- Lưới ----------
def test_luoi():
    k = op.tim_luoi(lambda x: (x - 2) ** 2, [0, 1, 2.5, 4])
    assert (k.x, k.f, k.so_lan_goi, k.trang_thai) == (2.5, 0.25, 4, op.TRONG_KHOANG)
    assert op.tim_luoi(lambda x: x, [0, 1, 2]).trang_thai == op.SAT_BIEN


@pytest.mark.parametrize("gia_tri, khoang", [
    ([3, 1, 2, 0, 5], [(0, 2), (2, 4)]),
    ([3, 1, 1, 2], [(0, 3)]),       # đáy nằm giữa hai điểm lưới có cùng giá trị
    ([1, 1, 2, 3], []),             # đoạn phẳng chạm đầu lưới
    ([1, 2, 3], []), ([3, 2, 1], []), ([1, 1, 1], [])])
def test_khoang_cuc_tieu(gia_tri, khoang):
    assert op.khoang_cuc_tieu(list(range(len(gia_tri))), gia_tri) == khoang


def test_chi_phi_gom_ca_luoi():
    q = op.luoi_roi_tinh_chinh(lambda x: (x - 2.2) ** 2, np.arange(0, 5.1, 0.5), op.khoang_vang)
    assert q.so_lan_goi_luoi == 11 and q.so_lan_goi == 11 + 17
    assert q.x == pytest.approx(2.2, abs=1e-3)


# ---------- Mở rộng miền và nghiệm suy biến ----------
@pytest.mark.parametrize("dau", [1, -1])
def test_mo_rong_mien_dung_mot_lan(dau):
    """Cực tiểu ở 6, miền [0, 5]: mở rộng một lần tới 7 thì tìm được. Cực tiểu ở 9 thì không."""
    luoi = np.arange(0, 5.1, 0.5) if dau > 0 else np.arange(-5, 0.1, 0.5)
    q = op.luoi_roi_tinh_chinh(lambda x: (x - dau * 6) ** 2, luoi, op.brent_co_chan)
    assert q.x == pytest.approx(dau * 6, abs=1e-3) and q.trang_thai == op.TRONG_KHOANG
    assert q.so_lan_goi_luoi == 15
    q = op.luoi_roi_tinh_chinh(lambda x: (x - dau * 9) ** 2, luoi, op.brent_co_chan)
    assert (q.x, q.trang_thai, q.x_bien, q.so_lan_goi) == (None, op.SAT_BIEN, dau * 7, 15)


def test_bien_thap_hon_cuc_tieu_trong():
    """Như alpha của equal-width: có đáy trong miền nhưng đầu miền thấp hơn. Báo đáy trong, ghi biên riêng."""
    ham = lambda x: math.cos(x) if x < 5 else math.cos(5) - 3 * (x - 5)  # noqa: E731
    q = op.luoi_roi_tinh_chinh(ham, np.arange(0, 8.1, 0.5), op.brent_co_chan)
    assert q.x == pytest.approx(math.pi, abs=1e-3)
    assert q.trang_thai == op.SAT_BIEN and q.x_bien == 10 and q.f_bien < q.f


# ---------- Đầu vào sai ----------
@pytest.mark.parametrize("pp", PHUONG_PHAP)
@pytest.mark.parametrize("a, b, xatol", [(1, 1, 1e-3), (2, 1, 1e-3), (0, 1, 0), (0, math.inf, 1e-3), (math.nan, 1, 1)])
def test_dau_vao_sai(pp, a, b, xatol):
    with pytest.raises(ValueError):
        pp(abs, a, b, xatol)


@pytest.mark.parametrize("pp", PHUONG_PHAP)
def test_nan_bao_loi_va_vo_cuc_thi_tranh(pp):
    with pytest.raises(ValueError, match="NaN"):
        pp(lambda x: math.nan, 0, 1)
    k = pp(lambda x: math.inf if x < 1 else (x - 2) ** 2, 0, 5)
    assert k.x == pytest.approx(2, abs=1e-3)


@pytest.mark.parametrize("luoi", [[1], [1, 1], [2, 1]])
def test_luoi_sai(luoi):
    with pytest.raises(ValueError):
        op.tim_luoi(abs, luoi)
