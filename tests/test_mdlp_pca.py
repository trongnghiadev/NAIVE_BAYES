"""Kiểm tra MDLP (E1), PCA (E2) và isotonic (M10c)."""

import numpy as np
import pandas as pd
import pytest
from sklearn.decomposition import PCA as PCA_SK
from sklearn.isotonic import IsotonicRegression
from sklearn.preprocessing import StandardScaler

import calibration as ca
import mdlp
import run_extensions as rx
import split
from categorical_nb import QuyTrinhPhanLoai
from evaluation import chay_cv
from pca import PCA


@pytest.fixture(scope="module")
def train():
    return *split.doc_phan("train"), split.doc_fold()


# ---------- MDLP ----------
def test_mdlp_tinh_tay_nhan():
    """Nhật ký ngày 18: 0,0,1,1. H = 1, Gain = 1, Delta = log2 7 - 2, ngưỡng (log2 3 + 0,807) / 4 = 0,598: nhận 2,5."""
    assert mdlp.diem_cat([1, 2, 3, 4], [0, 0, 1, 1]).tolist() == [2.5]


def test_mdlp_tinh_tay_tu_choi():
    """0,1,0,1: Gain lớn nhất 0,311 < (log2 3 + 0,644) / 4 = 0,557, nên không cắt."""
    dem, trai, phai = np.array([2, 2]), np.array([1, 0]), np.array([1, 2])
    assert mdlp.entropy(phai) == pytest.approx(0.918296, abs=1e-6)
    assert 1 - 3 / 4 * mdlp.entropy(phai) == pytest.approx(0.311278, abs=1e-6)
    assert not mdlp.duoc_nhan(dem, trai, phai)
    assert mdlp.diem_cat([1, 2, 3, 4], [0, 1, 0, 1]).size == 0


def test_mdlp_nhieu_doan_va_gia_tri_trung():
    x = np.repeat([1.0, 2, 3, 4, 5, 6], 50)
    y = np.repeat([0, 0, 1, 1, 0, 0], 50)
    assert mdlp.diem_cat(x, y).tolist() == [2.5, 4.5]
    assert mdlp.diem_cat(np.ones(100), np.arange(100) % 2).size == 0
    assert mdlp.diem_cat(np.arange(100), np.zeros(100, int)).size == 0


def test_mdlp_bo_bien_nhieu():
    """Biến độc lập với nhãn thường không có điểm cắt nào: tối đa 1 trong 40 biến nhiễu được cắt."""
    g = np.random.default_rng(0)
    y = g.integers(0, 2, 2000)
    assert sum(mdlp.diem_cat(g.random(2000), y).size > 0 for _ in range(40)) <= 1


def test_mdlp_chi_dung_phan_hoc(train):
    """Dự đoán không đổi bộ rời rạc hóa; nhãn của phần kiểm định không được đưa vào đâu cả."""
    X, y, _ = train
    m = mdlp.QuyTrinhMDLP().fit(X.iloc[:3000], y.iloc[:3000])
    k = m.roi_rac.k_.copy()
    lp = m.log_xac_suat(X.iloc[3000:3100])
    pd.testing.assert_series_equal(m.roi_rac.k_, k)
    assert np.isfinite(lp).all() and (k >= 1).all() and (k[[c for c in X if c.startswith("weekday")]] == 2).all()


# ---------- PCA ----------
def test_pca_khop_scikit_learn(train):
    X = train[0].iloc[:3000]
    p = PCA(0.9).fit(X)
    Z = StandardScaler().fit_transform(X)
    q = PCA_SK(0.9, svd_solver="full").fit(Z)
    assert p.so_thanh_phan_ == q.n_components_
    np.testing.assert_allclose(p.ty_le_phuong_sai_[:p.so_thanh_phan_], q.explained_variance_ratio_, atol=1e-10)
    np.testing.assert_allclose(np.abs(p.transform(X)), np.abs(q.transform(Z)), atol=1e-7)  # dấu của hướng tùy ý


def test_pca_khong_con_tuong_quan(train):
    Z = PCA(0.8).fit_transform(train[0].iloc[:3000])
    R = np.corrcoef(Z, rowvar=False)
    assert np.abs(R - np.eye(len(R))).max() < 1e-10


# ---------- Isotonic ----------
def test_pava_tinh_tay():
    """Nhật ký ngày 18: tỷ lệ 0; 1; 0; 1 với mỗi nhóm một bài. Nhóm 2 và 3 vi phạm thứ tự nên gộp thành 1/2."""
    assert ca.pava([0, 1, 0, 1], [1, 1, 1, 1]) == [[0, 0, 0], [0.5, 1, 2], [1, 3, 3]]


@pytest.mark.parametrize("seed", range(5))
def test_isotonic_khop_scikit_learn(seed):
    g = np.random.default_rng(seed)
    u = g.normal(size=2000).round(1 if seed % 2 else 9)
    y = (g.random(2000) < 1 / (1 + np.exp(-u))).astype(int)
    moi = np.linspace(-6, 6, 501)
    sk = IsotonicRegression(y_min=1e-6, y_max=1 - 1e-6, out_of_bounds="clip").fit(u, y)
    m = ca.Isotonic().fit(u, y)
    np.testing.assert_allclose(np.exp(m.log_xac_suat(moi)[:, 1]), sk.predict(moi), atol=1e-9)
    assert (np.diff(m.moc_p_) >= 0).all()


def test_m10c_so_doi_chieu(train):
    """🔢 M6 10 khoảng + isotonic: 0,628 / 0,645."""
    cs = chay_cv(*train, lambda: ca.MoHinhHieuChinh(lambda: QuyTrinhPhanLoai("equal_frequency", 10), "isotonic")).chi_so
    assert cs["log_loss"].mean() == pytest.approx(0.628, abs=1.1e-3) and cs["macro_f1"].mean() == pytest.approx(0.645, abs=1e-3)


def test_ket_qua_da_luu():
    b = pd.read_csv(rx.THU_MUC_KET_QUA / "hieu_chinh_2x4.csv")
    assert len(b) == 16 and b.groupby(["so_khoang", "alpha"])["hieu_chinh"].nunique().eq(4).all()
