"""Kiểm tra Categorical NB: bảng tần suất tính tay, tổng xác suất, đối chiếu scikit-learn, biên."""

import numpy as np
import pandas as pd
import pytest
from sklearn import naive_bayes as sk

import run_categorical as rc
import split
from categorical_nb import CategoricalNB, QuyTrinhPhanLoai
from evaluation import chay_cv

# Ví dụ 6 mẫu của nhật ký ngày 9: biến A có K = 3, biến B có K = 2.
X6 = np.array([[0, 0], [0, 1], [1, 0], [1, 1], [2, 1], [2, 1]])
Y6 = np.array([0, 0, 0, 1, 1, 1])


# ---------- Tính tay ----------
def test_bang_tan_suat_alpha_1():
    """N_0 = N_1 = 3. Biến A: (N+1)/6, biến B: (N+1)/5. Mẫu (2, 1): P(1|x) = 12/14 = 6/7."""
    m = CategoricalNB([3, 2]).fit(X6, Y6)
    np.testing.assert_allclose(np.exp(m.log_p_[0]), [[3 / 6, 2 / 6, 1 / 6], [1 / 6, 2 / 6, 3 / 6]])
    np.testing.assert_allclose(np.exp(m.log_p_[1]), [[3 / 5, 2 / 5], [1 / 5, 4 / 5]])
    assert np.exp(m.log_xac_suat([[2, 1]])[0, 1]) == pytest.approx(6 / 7, abs=1e-15)


def test_khai_du_k_lam_giam_xac_suat():
    """K = 5 thay cho 3: mẫu số 3 + 5 = 8, tổng xác suất ba nhóm có thật chỉ còn 6/8."""
    m = CategoricalNB([5, 2]).fit(X6, Y6)
    assert np.exp(m.log_p_[0][:, :3]).sum(axis=1) == pytest.approx([6 / 8, 6 / 8])


# ---------- Tính chất ----------
@pytest.mark.parametrize("alpha", [1e-4, 1.0, 1e5])
def test_xac_suat_cong_lai_bang_1(alpha):
    g = np.random.default_rng(0)
    k = [1, 2, 7, 10]
    M = np.column_stack([g.integers(0, v, 300) for v in k])
    m = CategoricalNB(k, alpha).fit(M, g.integers(0, 2, 300))
    for bang in m.log_p_:
        np.testing.assert_allclose(np.exp(bang).sum(axis=1), 1, atol=1e-13)


def test_alpha_rat_lon_keo_ve_phan_phoi_deu():
    m = CategoricalNB([3, 2], 1e12).fit(X6, Y6)
    np.testing.assert_allclose(np.exp(m.log_p_[0]), 1 / 3, atol=1e-11)


def test_bien_mot_khoang_khong_dong_gop():
    H = np.column_stack([X6, np.zeros(6, dtype=int)])
    a, b = CategoricalNB([3, 2]).fit(X6, Y6), CategoricalNB([3, 2, 1]).fit(H, Y6)
    np.testing.assert_allclose(a.log_xac_suat(X6), b.log_xac_suat(H), atol=1e-15)


# ---------- Đối chiếu scikit-learn ----------
@pytest.mark.parametrize("alpha", [1e-4, 1.0, 10 ** 3.5])
@pytest.mark.parametrize("d", [1, 30])
def test_khop_sklearn_du_lieu_gia(alpha, d):
    g = np.random.default_rng(d)
    k = g.integers(2, 11, d)
    y = (g.random(500) < 0.3).astype(int)
    M = np.minimum((g.random((500, d)) ** (1 + y[:, None]) * k).astype(int), k - 1)
    a = CategoricalNB(k, alpha).fit(M, y)
    b = sk.CategoricalNB(alpha=alpha, min_categories=k).fit(M, y)
    assert np.abs(np.exp(a.log_xac_suat(M)) - b.predict_proba(M)).max() < 1e-10


@pytest.fixture(scope="module")
def train():
    return *split.doc_phan("train"), split.doc_fold()


@pytest.mark.parametrize("ma", ["M5_10", "M6_10"])
def test_khop_sklearn_fold_1(train, ma):
    X, y, ((hoc, kd), *_) = train
    m = QuyTrinhPhanLoai(*rc.CAU_HINH[ma]).fit(X.iloc[hoc], y.iloc[hoc])
    H, K = m.roi_rac.transform(X.iloc[hoc]), m.roi_rac.transform(X.iloc[kd])
    b = sk.CategoricalNB(min_categories=m.roi_rac.k_.to_numpy()).fit(H, y.iloc[hoc])
    assert np.abs(np.exp(m.log_xac_suat(X.iloc[kd])) - b.predict_proba(K)).max() < 1e-10


@pytest.mark.parametrize("cau_hinh, so", [
    (("equal_width", 10), [0.7667, 0.6321, 0.6784]),
    (("equal_frequency", 10), [0.8846, 0.6467, 0.7015]),
    (("equal_frequency", 10, 10 ** 3.5), [0.6318, 0.6388, 0.6976]),
    (("equal_frequency", 10, 10 ** 3.5, 2), [0.6479, 0.6111, 0.6976])])
def test_khop_so_tham_do(train, cau_hinh, so):
    m = chay_cv(*train, lambda: QuyTrinhPhanLoai(*cau_hinh)).chi_so.mean()
    assert m[["log_loss", "macro_f1", "roc_auc"]].to_numpy() == pytest.approx(so, abs=6e-5)


# ---------- Trường hợp biên ----------
def test_mot_lop_bao_loi():
    with pytest.raises(ValueError, match="hai lớp"):
        CategoricalNB([3, 2]).fit(X6, np.zeros(6, dtype=int))


@pytest.mark.parametrize("hang", [[3, 0], [-1, 0], [0.5, 0], [0, 2]])
def test_ma_ngoai_mien_bao_loi(hang):
    with pytest.raises(ValueError, match="Mã"):
        CategoricalNB([3, 2]).fit(X6, Y6).log_xac_suat([hang])


@pytest.mark.parametrize("alpha", [0, -1, np.inf, np.nan])
def test_alpha_khong_hop_le(alpha):
    with pytest.raises(ValueError):
        CategoricalNB([3, 2], alpha)


def test_gia_tri_ngoai_mien_vao_khoang_bien():
    """Qua quy trình đầy đủ, giá trị vượt xa phần học nhận cùng dự đoán với giá trị biên."""
    g = np.random.default_rng(0)
    X = pd.DataFrame({"num_hrefs": g.normal(size=200), "is_weekend": g.integers(0, 2, 200)})
    m = QuyTrinhPhanLoai("equal_width", 5).fit(X, pd.Series(g.integers(0, 2, 200)))
    lon = X["num_hrefs"].max()
    ra = m.log_xac_suat(pd.DataFrame({"num_hrefs": [lon, lon * 1e9], "is_weekend": [0, 0]}))
    assert (ra[0] == ra[1]).all()
