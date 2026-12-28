"""Kiểm tra Temperature Scaling, Platt, hiệu chỉnh lồng trong phần học và số đối chiếu ngày 15."""

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression

import calibration as ca
import run_calibration as rc
import split
from categorical_nb import CategoricalNB, QuyTrinhPhanLoai
from discretization import RoiRac
from evaluation import chay_cv, chi_so
from optimization import KetQuaTimKiem, SAT_BIEN, TRONG_KHOANG


@pytest.fixture(scope="module")
def zy():
    """Log-odds đúng u, nhãn sinh từ sigmoid(u); mô hình báo z = 4u + 1 nên T gần 4, A = 1/4, B = -1/4."""
    g = np.random.default_rng(3)
    u = g.normal(size=20_000)
    return 4 * u + 1, (g.random(20_000) < 1 / (1 + np.exp(-u))).astype(int)


@pytest.fixture(scope="module")
def train():
    return *split.doc_phan("train"), split.doc_fold()


# ---------- Tính tay ----------
def test_temperature_tinh_tay():
    """Nhật ký ngày 15: 4 bài cùng |z| = 2 ln 3, đoán đúng 3 trên 4. Xác suất tốt nhất là 0,75, tức
    log-odds ln 3, nên T = 2 ln 3 / ln 3 = 2 và Log Loss bằng entropy của 0,75, là 0,562335."""
    z, y = 2 * np.log(3) * np.array([1, 1, 1, 1.0]), np.array([1, 1, 1, 0])
    t = ca.Temperature(1e-8).fit(z, y)
    assert t.T_ == pytest.approx(2, abs=1e-6)
    np.testing.assert_allclose(np.exp(t.log_xac_suat(z)), [[0.25, 0.75]] * 4, atol=1e-7)
    assert ca.mat_mat(z / t.T_, y) == pytest.approx(0.562335, abs=1e-6)


# ---------- Tính chất ----------
def test_tim_lai_tham_so_da_biet(zy):
    z, y = zy
    assert ca.Temperature().fit(z - 1, y).T_ == pytest.approx(4, rel=0.05)
    p = ca.Platt().fit(z, y)
    assert (p.A_, p.B_) == (pytest.approx(0.25, abs=0.01), pytest.approx(-0.25, abs=0.03))


def test_temperature_khong_doi_thu_hang_va_nhan(zy):
    z, y = zy
    a, b = (chi_so(y, m.fit(z, y).log_xac_suat(z)) for m in (ca.KhongHieuChinh(), ca.Temperature()))
    assert a["roc_auc"] == pytest.approx(b["roc_auc"], abs=1e-12)
    assert all(a[c] == b[c] for c in ("tp", "fp", "fn", "tn"))
    assert b["log_loss"] < a["log_loss"] and b["ece"] < a["ece"]


def test_platt_khop_logistic_regression(zy):
    """Cùng hàm mục tiêu với hồi quy logistic một biến gần như không phạt."""
    z, y = zy
    lr = LogisticRegression(C=1e10, tol=1e-10, max_iter=1000).fit(z[:, None], y)
    p = ca.Platt().fit(z, y)
    assert (p.A_, p.B_) == (pytest.approx(lr.coef_[0, 0], abs=1e-6), pytest.approx(lr.intercept_[0], abs=1e-6))
    assert ca.mat_mat(p.A_ * z + p.B_, y) <= ca.mat_mat(z / ca.Temperature().fit(z, y).T_, y)


def test_ham_muc_tieu_nhiet_do_don_dinh(zy):
    """Lồi theo 1/T nên đơn đỉnh theo log10(T): trên lưới dày, J chỉ đổi chiều một lần."""
    z, y = zy
    d = np.sign(np.diff([ca.mat_mat(z / 10 ** t, y) for t in np.linspace(*ca.MIEN_LOG_T, 201)]))
    assert (np.diff(d) != 0).sum() == 1 and d[0] < 0 < d[-1]


def test_khong_tran_so():
    lp = ca.log_p_tu_log_odds([1e4, -1e4, 0])
    np.testing.assert_allclose(lp, [[-1e4, 0], [0, -1e4], [-np.log(2)] * 2], atol=1e-300)


# ---------- Trường hợp biên ----------
def test_tach_hoan_toan_thi_bao_loi():
    """Hai lớp tách được hoàn toàn: T -> 0, A -> vô cực, không có cực tiểu hữu hạn."""
    z, y = np.array([-2, -1, 1, 2.0]), np.array([0, 0, 1, 1])
    with pytest.raises(RuntimeError, match="Không tìm được T"):
        ca.Temperature().fit(z, y)
    for k in (1, 100, -1):
        with pytest.raises(RuntimeError, match="tách được hoàn toàn"):
            ca.Platt().fit(z * k, y)


def test_diem_nguoc_chieu_thi_temperature_bao_loi(zy):
    """z ngược dấu với nhãn: T tốt nhất là vô cực, không được trả về một T ở biên."""
    with pytest.raises(RuntimeError, match="sát biên"):
        ca.Temperature().fit(-zy[0], zy[1])


@pytest.mark.parametrize("z, y", [([1, 2], [1, 1]), ([1, np.inf], [0, 1]), ([1, 2, 3], [0, 1])])
@pytest.mark.parametrize("lop", [ca.Temperature, ca.Platt])
def test_dau_vao_sai(lop, z, y):
    with pytest.raises(ValueError):
        lop().fit(np.array(z, dtype=float), np.array(y))


# ---------- Không rò rỉ ----------
class NenGhiLai:
    """Mô hình nền giả: ghi lại các bài đã học; z là một đặc trưng, trộn với dấu vết của phần học."""

    da_hoc = []

    def fit(self, X, y):
        NenGhiLai.da_hoc.append(set(X.index))
        self.bai = set(X.index)
        return self

    def log_xac_suat(self, X):
        assert not self.bai & set(X.index)  # không bao giờ dự đoán bài đã học
        return ca.log_p_tu_log_odds(X["a"])


@pytest.mark.parametrize("cach, so_lan_hoc", [("khong", 1), ("temperature", 6), ("platt", 6)])
def test_hieu_chinh_chi_dung_phan_hoc(cach, so_lan_hoc, zy):
    z, y = zy[0][:3000], zy[1][:3000]
    X, y = pd.DataFrame({"a": z}), pd.Series(y)
    NenGhiLai.da_hoc = []
    m = ca.MoHinhHieuChinh(NenGhiLai, cach).fit(X.iloc[:2000], y.iloc[:2000])
    m.log_xac_suat(X.iloc[2000:])
    assert len(NenGhiLai.da_hoc) == so_lan_hoc
    assert set().union(*NenGhiLai.da_hoc) == set(range(2000)) and len(NenGhiLai.da_hoc[-1]) == 2000


def test_alpha_toi_uu_chon_trong_phan_hoc(train):
    """Đổi nhãn của phần kiểm định không được làm đổi alpha, T đã chọn."""
    X, y = train[0].iloc[:3000], train[1].iloc[:3000]
    m = ca.MoHinhHieuChinh(None, "temperature", rc.chinh_alpha(3)).fit(X.iloc[:2400], y.iloc[:2400])
    assert 0 < m.tao_.log10_alpha < 5
    assert m.nen_.mo_hinh.alpha == 10 ** m.tao_.log10_alpha
    assert m.nen_.mo_hinh.n_lop_.sum() == 2400


def test_canh_bao_khi_alpha_sat_bien(monkeypatch):
    """Tìm alpha dừng ở biên thì phải cảnh báo và giữ trạng thái cho tham_so.csv."""
    k = KetQuaTimKiem(4.9, 0.6, SAT_BIEN, [], [], [])
    monkeypatch.setattr(rc, "MucTieuAlpha", lambda *a: None)
    monkeypatch.setattr(rc, "tim", lambda *a: (k, (4.9, 0.6, 8), None))
    with pytest.warns(RuntimeWarning, match="sát biên"):
        ham = rc.chinh_alpha(3)(None, None, None)
    assert (ham.log10_alpha, ham.trang_thai) == (4.9, SAT_BIEN)


# ---------- Số đối chiếu ----------
class NhuThamDo(ca.MoHinhHieuChinh):
    """Rời rạc hóa trước rồi mới chia fold trong. Cách chính thức học lại biên khoảng trong từng fold trong."""

    def fit(self, X, y):
        self.roi_rac_ = RoiRac("equal_frequency", 10)
        M = pd.DataFrame(np.asarray(self.roi_rac_.fit_transform(X)))
        self.tao = lambda: CategoricalNB(list(self.roi_rac_.k_))
        return super().fit(M, y)

    def log_xac_suat(self, X):
        return super().log_xac_suat(np.asarray(self.roi_rac_.transform(X)))


@pytest.mark.parametrize("cach, so", [("temperature", [0.6274, 0.6467, 0.0211]), ("platt", [0.6265, 0.6427, 0.0107])])
def test_m6_10_khop_so_tham_do(train, cach, so):
    """Làm đúng cách của bản thăm dò: biên khoảng học một lần trên cả phần học, 5 fold trong dùng chung."""
    k = chay_cv(*train, lambda: NhuThamDo(None, cach))
    np.testing.assert_allclose(k.chi_so[["log_loss", "macro_f1", "ece"]].mean(), so, atol=6e-5)
    if cach == "temperature":
        np.testing.assert_allclose([m.hieu_chinh_.T_ for m in k.mo_hinh], [3.81, 3.82, 3.82, 3.87, 3.82], atol=0.00501)
        assert [m.hieu_chinh_.so_lan_goi_ for m in k.mo_hinh] == [14] * 5


def test_ket_qua_da_luu():
    """Số chính thức lệch bản thăm dò rất ít dù tiền xử lý được học lại trong fold trong; Temperature
    không đổi nhãn nào; bảng O1 đủ các hàm mục tiêu x bốn phương pháp."""
    ts = pd.read_csv(rc.THU_MUC_KET_QUA / "tham_so.csv").set_index("cau_hinh")
    np.testing.assert_allclose(ts.loc["M3_T", "T"], [8.13, 8.51, 8.05, 8.30, 8.18], atol=0.02)
    np.testing.assert_allclose(ts.loc["M10_10", "T"], [3.81, 3.82, 3.82, 3.87, 3.82], atol=0.02)
    th = pd.read_csv(rc.THU_MUC_KET_QUA / "thiet_ke_alpha_hieu_chinh.csv").set_index("cau_hinh")
    np.testing.assert_allclose(th.loc[["M10_10", "M10b_10"], ["log_loss", "macro_f1", "ece"]],
                               [[0.6274, 0.6467, 0.0211], [0.6265, 0.6427, 0.0107]], atol=2e-4)
    bb = pd.read_csv(rc.THU_MUC_KET_QUA / "bat_bien_temperature.csv")
    assert (bb["so_nhan_bi_doi"] == 0).all() and (bb["lech_roc_auc_lon_nhat"] < 1e-9).all()
    o1 = pd.read_csv(rc.THU_MUC_KET_QUA / "o1_day_du.csv")
    assert o1.groupby("ham_muc_tieu")["phuong_phap"].nunique().to_dict() == dict.fromkeys(
        ["alpha_EF3", "alpha_EF10", "alpha_EW10", "var_smoothing_YJ", "T_EF3", "T_EF10"], 4)
    assert (ts["trang_thai_alpha"].dropna() == TRONG_KHOANG).all() and ts["trang_thai_alpha"].count() == 30
