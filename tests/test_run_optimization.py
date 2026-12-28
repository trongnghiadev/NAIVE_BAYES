"""Kiểm tra hàm mục tiêu của O1, cách tính chi phí và số đối chiếu ngày 14."""

import numpy as np
import pandas as pd
import pytest

import optimization as op
import run_optimization as ro
import split
from categorical_nb import QuyTrinhPhanLoai
from evaluation import chay_cv
from run_gaussian import tao as tao_gaussian


@pytest.fixture(scope="module")
def train():
    return *split.doc_phan("train"), split.doc_fold()


@pytest.fixture(scope="module")
def nho(train):
    """4.000 bài, 2 fold: đủ để so J với cách fit lại từ đầu."""
    X, y, _ = train
    vt = np.arange(4000)
    return X.iloc[:4000], y.iloc[:4000], [(vt[vt % 2 != k], vt[vt % 2 == k]) for k in (0, 1)]


@pytest.fixture(scope="module")
def ef10(train):
    return ro.MucTieuAlpha(*train, "equal_frequency", 10)


# ---------- J tính nhanh phải bằng J fit lại từ đầu ----------
@pytest.mark.parametrize("kieu, b", [("equal_frequency", 3), ("equal_width", 10)])
@pytest.mark.parametrize("t", [-4.0, 0.0, 3.7])
def test_muc_tieu_alpha_khop_chay_cv(nho, kieu, b, t):
    J = ro.MucTieuAlpha(*nho, kieu, b)
    J(2.0)  # gọi ở tham số khác trước: không được để lại dấu vết
    cs = chay_cv(*nho, lambda: QuyTrinhPhanLoai(kieu, b, 10 ** t)).chi_so
    assert J(t) == pytest.approx(cs["log_loss"].mean(), abs=1e-11)
    assert J.chi_so(t)["macro_f1"] == pytest.approx(cs["macro_f1"].mean(), abs=1e-15)


# Mẫu nhỏ: Brent của scipy trong Yeo-Johnson gặp -inf ở vài lambda thử, xem test_mixed_nb.py
@pytest.mark.filterwarnings("ignore:invalid value encountered:RuntimeWarning")
@pytest.mark.parametrize("t", [-9.0, 0.4])
def test_muc_tieu_var_smoothing_khop_chay_cv(nho, t):
    cs = chay_cv(*nho, lambda: tao_gaussian("M3", 10 ** t)).chi_so
    assert ro.MucTieuVarSmoothing(*nho)(t) == pytest.approx(cs["log_loss"].mean(), rel=1e-12)


# ---------- Quy trình tìm ----------
def test_luoi_deu():
    np.testing.assert_array_equal(ro.luoi_deu(-4, 5, 0.5), np.arange(-4, 5.1, 0.5))
    assert len(ro.luoi_deu(3, 4, 1e-3)) == 1001


def test_luoi_min_khong_tinh_lai_hai_dau():
    k = ro.luoi_min(lambda x: (x - 3.6) ** 2, 3, 4, 1e-3)
    assert k.so_lan_goi == 999 and k.x == pytest.approx(3.6)
    assert k.vet[0][0] > 3 and k.vet[-1][0] < 4


class HamGia:
    """Hai đáy: t = 1 (cao hơn, phân loại được) và t = 4 (thấp hơn, đoán toàn Popular)."""

    ll_m0b = 0.6

    def __call__(self, t):
        return min((t - 1) ** 2 + 0.5, (t - 4) ** 2)

    def chi_so(self, t):
        return {"tp": 5, "fp": 5, "tn": 0 if t > 3 else 1, "fn": 0, "macro_f1": 0.5, "roc_auc": 0.5,
                "log_loss": self(t)}


def test_khong_nhan_cuc_tieu_suy_bien():
    k, (x, f, n), sb = ro.tim(HamGia(), (0, 5), op.brent_co_chan)
    assert x == pytest.approx(1, abs=1e-3) and sb[0] == pytest.approx(4, abs=1e-3)
    assert k.so_lan_goi == 11 + n + sb[2]  # chi phí gồm lưới thưa và cả hai khoảng


@pytest.mark.parametrize("ll_m0b, dat", [(0.6, 1), (0.4, 0)])
def test_cuc_tieu_kem_m0b_van_bao_cao_nhung_khong_dat(ll_m0b, dat):
    """Đáy t = 1 có J = 0,5: đạt khi M0b là 0,6; khi M0b là 0,4 chỉ còn là cực tiểu địa phương."""
    J = HamGia()
    J.ll_m0b = ll_m0b
    d = ro.dong_o1("gia", "Brent", J, ro.tim(J, (0, 5), op.brent_co_chan)[0])
    assert d["nghiem_log10"] == pytest.approx(1, abs=1e-3) and d["dat_yeu_cau"] == dat


def test_la_suy_bien():
    c = {"tp": 5, "fp": 5, "tn": 5, "fn": 5, "log_loss": 0.65}
    assert not ro.la_suy_bien(c, 0.69)
    assert ro.la_suy_bien(c, 0.65)  # không tốt hơn M0b
    assert ro.la_suy_bien(c | {"tn": 0, "fn": 0}, 0.69) and ro.la_suy_bien(c | {"tp": 0, "fp": 0}, 0.69)


def test_m0b_cua_muc_tieu_khop_ket_qua_da_luu(ef10):
    assert ef10.ll_m0b == pytest.approx(ro.log_loss_m0b(), abs=1e-6)


@pytest.mark.parametrize("day", [3.587, 3.0004, 3.5, 3.95])
def test_luoi_nhieu_tang(day):
    """Khoảng dài 1: 9 điểm bước 0,1, rồi 18 điểm bước 0,01 và 18 điểm bước 0,001 (ít hơn khi đáy sát biên)."""
    k = ro.luoi_nhieu_tang(lambda t: (t - day) ** 2, 3, 4, 1e-3)
    assert abs(k.x - day) <= 1e-3 and k.so_lan_goi <= 45 and len({t for t, _ in k.vet}) == k.so_lan_goi
    if day in (3.587, 3.5):
        assert k.so_lan_goi == 45 and k.trang_thai == op.TRONG_KHOANG
    if day == 3.0004:
        assert k.trang_thai == op.SAT_BIEN


def test_do_thoi_gian_la_trung_vi():
    dem = []
    giay, kq = ro.do_thoi_gian(lambda: dem.append(1) or len(dem), 5)
    assert giay >= 0 and kq == 5 and len(dem) == 5


# ---------- Số đối chiếu ----------
def test_alpha_ef10_khop_so_tham_do(ef10):
    """Trên [3, 4]: nghiệm 3,584, Log Loss 0,6306, Brent 8 và Golden 17 lần gọi."""
    b, g = op.brent_co_chan(ef10, 3, 4), op.khoang_vang(ef10, 3, 4)
    assert (b.x, b.f) == (pytest.approx(3.5841, abs=1e-3), pytest.approx(0.63059, abs=1e-5))
    assert (b.so_lan_goi, g.so_lan_goi) == (8, 17)
    assert g.x == pytest.approx(b.x, abs=1e-3)


@pytest.mark.parametrize("ham, nghiem, ll, brent", [
    ("alpha_EF10", 3.584, 0.6306, 8), ("alpha_EW10", 2.515, 0.7133, 10), ("var_smoothing_YJ", 0.389, 0.6620, 8)])
def test_bang_o1_da_luu_khop_so_tham_do(ham, nghiem, ll, brent):
    b = pd.read_csv(ro.THU_MUC_KET_QUA / "o1_so_sanh.csv").query("ham_muc_tieu == @ham").set_index("phuong_phap")
    assert len(b) == 3 and (b["so_lan_goi_luoi_thua"].nunique() == 1)
    np.testing.assert_allclose(b["nghiem_log10"], nghiem, atol=1.6e-3)
    np.testing.assert_allclose(b["log_loss"], ll, atol=6e-5)
    assert (b.loc["Brent", "so_lan_goi_khoang_nay"], b.loc["Golden Section", "so_lan_goi_khoang_nay"]) == (brent, 17)


def test_equal_width_o_bien_la_suy_bien():
    """Ở 10^5 mô hình chỉ đoán Popular, Macro-F1 0,348; nghiệm suy biến được ghi riêng, không được nhận."""
    ks = pd.read_csv(ro.THU_MUC_KET_QUA / "o1_khao_sat.csv").query("ham_muc_tieu == 'alpha_EW10'")
    bien = ks[ks["log10_tham_so"] == 5].iloc[0]
    assert bien["macro_f1"] == pytest.approx(0.348, abs=5e-4) and bien["ty_le_doan_popular"] == 1
    o1 = pd.read_csv(ro.THU_MUC_KET_QUA / "o1_so_sanh.csv").query("ham_muc_tieu == 'alpha_EW10'")
    assert (o1["nghiem_suy_bien"] > 5).all() and (o1["log_loss_suy_bien"] < o1["log_loss"]).all()
    assert (o1["dat_yeu_cau"] == 0).all()  # đáy địa phương 10^2,515 kém M0b


def test_luoi_nhieu_tang_cung_nghiem_voi_brent():
    cot = ["ham_muc_tieu", "nghiem_log10", "log_loss"]
    a, b = (pd.read_csv(ro.THU_MUC_KET_QUA / f"{t}.csv") for t in ("o1_luoi_nhieu_tang", "o1_so_sanh"))
    a, b = a[cot].set_index("ham_muc_tieu"), b[b["phuong_phap"] == "Brent"][cot].set_index("ham_muc_tieu")
    assert (abs(a - b).max() <= [1.1e-3, 2e-6]).all()


def test_mo_hinh_da_toi_uu_dung_nghiem_brent(ef10):
    o1 = pd.read_csv(ro.THU_MUC_KET_QUA / "o1_so_sanh.csv").query("phuong_phap == 'Brent'").set_index("ham_muc_tieu")
    cs = pd.read_csv(ro.THU_MUC_KET_QUA / "chi_so_fold.csv").groupby("cau_hinh")["log_loss"].mean()
    for ma, ham in (("M7", "alpha_EF3"), ("M7_10", "alpha_EF10"), ("M4", "var_smoothing_YJ")):
        assert cs[ma] == pytest.approx(o1.loc[ham, "log_loss"], abs=2e-6)
    assert ef10(o1.loc["alpha_EF10", "nghiem_log10"]) == pytest.approx(cs["M7_10"], abs=2e-6)
