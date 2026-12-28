"""Kiểm tra Gaussian NB: ví dụ 6 mẫu tính tay, đối chiếu scikit-learn, trường hợp biên."""

import numpy as np
import pytest
from sklearn import naive_bayes as sk

import run_gaussian as rg
import split
from naive_bayes import GaussianNB
from numerical import log_softmax

# Ví dụ 6 mẫu, 2 đặc trưng của nhật ký ngày 8.
X6 = np.array([[1, 4], [2, 5], [3, 6], [3, 1], [5, 3], [7, 5]], dtype=float)
Y6 = np.array([0, 0, 0, 1, 1, 1])


# ---------- Tính tay ----------
def test_vi_du_6_mau():
    """Lớp 0: trung bình (2, 5), phương sai (2/3, 2/3). Lớp 1: (5, 3), phương sai (8/3, 8/3).

    Tại x = (3, 4): tổng bình phương chia phương sai là 1,5 + 1,5 = 3 và 1,5 + 0,375 = 1,875.
    s_0 - s_1 = -1/2 [2 ln(2/3) - 2 ln(8/3) + 3 - 1,875] = ln 4 - 0,5625, nên P(1|x) = 0,304959.
    """
    m = GaussianNB(0).fit(X6, Y6)
    np.testing.assert_allclose(m.trung_binh_, [[2, 5], [5, 3]])
    np.testing.assert_allclose(m.phuong_sai_, [[2 / 3] * 2, [8 / 3] * 2])
    s = m.diem([[3, 4]])[0]
    assert s[0] == pytest.approx(np.log(0.5) - np.log(2 * np.pi * 2 / 3) - 1.5, abs=1e-14)
    assert s[0] - s[1] == pytest.approx(np.log(4) - 0.5625, abs=1e-14)
    assert np.exp(m.log_xac_suat([[3, 4]])[0, 1]) == pytest.approx(1 / (1 + 4 * np.exp(-0.5625)))
    assert 1 / (1 + 4 * np.exp(-0.5625)) == pytest.approx(0.304959, abs=1e-6)


def test_epsilon_la_var_smoothing_nhan_phuong_sai_lon_nhat():
    """Phương sai chung: biến 1 là 47/12, biến 2 là 8/3; epsilon = 0,1 * 47/12 cộng vào MỌI biến."""
    m = GaussianNB(0.1).fit(X6, Y6)
    assert m.epsilon_ == pytest.approx(0.1 * 47 / 12)
    np.testing.assert_allclose(m.phuong_sai_[0], [2 / 3 + 4.7 / 12] * 2)


# ---------- Đối chiếu scikit-learn ----------
@pytest.mark.parametrize("d", [1, 2, 58])
@pytest.mark.parametrize("vs", [1e-9, 1e-2, 10.0])
def test_khop_sklearn_du_lieu_gia(d, vs):
    g = np.random.default_rng(d)
    y = (g.random(400) < 0.3).astype(int)
    X = g.normal(size=(400, d)) * 10.0 ** g.uniform(-3, 3, d) + 0.5 * y[:, None]
    a, b = GaussianNB(vs).fit(X, y), sk.GaussianNB(var_smoothing=vs).fit(X, y)
    assert np.abs(np.exp(a.log_xac_suat(X)) - b.predict_proba(X)).max() < 1e-10


@pytest.fixture(scope="module")
def train():
    return *split.doc_phan("train"), split.doc_fold()


def test_lam_tron_rieng_tuong_duong_chuan_hoa(train):
    """Đề cương 4.4: hai cách làm trơn cho cùng xác suất khi chuẩn hóa cả 58 biến."""
    assert rg.kiem_tra_tuong_duong(*train)["lech_xac_suat_lon_nhat"].astype(float).max() < 1e-10


def test_khop_so_tham_do(train):
    """Số 🔢 của ngày 8. Log Loss có chặn chỉ khớp khi dùng đúng xác suất của scikit-learn, vì bản
    thăm dò lấy từ đó; với M1 và M1b, xác suất sát 1 lệch ở chữ số cuối đã đổi Log Loss có chặn."""
    so = {"M1": [1.0236, 0.4940, 0.6267], "M1b": [1.8014, 0.5879, 0.6716],
          "M2": [1.4863, 0.6211, 0.6729], "M3": [1.3682, 0.6185, 0.6825]}
    kq = {ma: rg.chay_cv(*train, lambda: rg.tao(ma)) for ma in so}
    d = rg.doi_chieu_sklearn(*train, kq).set_index("cau_hinh")
    for ma, (ll, f1, auc) in so.items():
        m = kq[ma].chi_so.mean()
        assert m[["macro_f1", "roc_auc"]].to_numpy() == pytest.approx([f1, auc], abs=6e-5), ma
        assert d.loc[ma, "log_loss_chan_tu_p_sklearn"] == pytest.approx(ll, abs=6e-5), ma
    assert d["lech_xac_suat_lon_nhat"].astype(float).max() < 1e-10


# ---------- log_softmax ----------
def test_log_softmax_khong_underflow():
    """exp(-1000) bằng 0 ở float64, nhưng tỷ lệ giữa hai lớp vẫn đúng: e^-1 và 1."""
    ra = log_softmax([[-1000, -1001], [-1e6, 0], [5, 5]])
    np.testing.assert_allclose(ra[0], [-np.log1p(np.exp(-1)), -1 - np.log1p(np.exp(-1))])
    assert ra[1].tolist() == [-1e6, 0]
    np.testing.assert_allclose(ra[2], -np.log(2))


@pytest.mark.parametrize("s", [[[-np.inf, -np.inf]], [[np.nan, 0]], [[np.inf, 0]]])
def test_log_softmax_bao_loi(s):
    with pytest.raises(ValueError):
        log_softmax(s)


# ---------- Trường hợp biên ----------
def test_mot_lop_bao_loi():
    with pytest.raises(ValueError, match="hai lớp"):
        GaussianNB().fit(X6, np.ones(6, dtype=int))


def test_bien_hang():
    """Biến hằng: có làm trơn thì không đổi xác suất; không làm trơn thì báo lỗi."""
    H = np.column_stack([X6, np.full(6, 7.0)])
    a = GaussianNB(0.01).fit(X6, Y6).log_xac_suat(X6)
    np.testing.assert_allclose(GaussianNB(0.01).fit(H, Y6).log_xac_suat(H), a, atol=1e-13)
    with pytest.raises(ValueError, match="phương sai"):
        GaussianNB(0).fit(H, Y6)


def test_gia_tri_rat_xa_van_huu_han():
    ra = GaussianNB().fit(X6, Y6).log_xac_suat([[1e6, -1e6]])
    assert np.isfinite(ra).all()


@pytest.mark.parametrize("sai", [np.nan, np.inf])
def test_gia_tri_khong_huu_han_bao_loi(sai):
    X = X6.copy()
    X[0, 0] = sai
    with pytest.raises(ValueError):
        GaussianNB().fit(X, Y6)


def test_khac_cot_bao_loi(train):
    X, y, _ = train
    m = GaussianNB().fit(X.iloc[:100], y.iloc[:100])
    with pytest.raises(ValueError, match="cột"):
        m.log_xac_suat(X.iloc[:5, ::-1])
