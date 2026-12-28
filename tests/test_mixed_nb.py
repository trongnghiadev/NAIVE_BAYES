"""Kiểm tra Naive Bayes hỗn hợp, hai đối chứng và tối ưu luân phiên."""

import numpy as np
import pandas as pd
import pytest
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression

import run_gaussian as rg
import run_mixed_controls as rm
import split
from categorical_nb import QuyTrinhPhanLoai
from evaluation import QuyTrinh, chay_cv
from mixed_nb import NaiveBayesHonHop, nhom_gaussian
from preprocessing import BIEN_SO, TienXuLySo


@pytest.fixture(scope="module")
def train():
    return *split.doc_phan("train"), split.doc_fold()


@pytest.fixture(scope="module")
def phan_1(train):
    """(X học, y học, X kiểm định) của fold 1."""
    X, y, ((hoc, kd), *_) = train
    return X.iloc[hoc], y.iloc[hoc], X.iloc[kd]


# ---------- Tính tay ----------
def test_vi_du_tinh_tay():
    """Ví dụ của nhật ký ngày 10: cộng prior một lần cho P(1|x) = 0,75; cộng hai lần cho 0,9.

    num_hrefs = 0, 1 ở cả hai lớp nên phần Gaussian triệt tiêu. is_weekend: lớp 0 (2 mẫu) có một
    số 1, lớp 1 (6 mẫu) có ba số 1, alpha = 1 cho 2/4 và 4/8, cũng triệt tiêu. Chỉ còn prior 6/8.
    """
    X = pd.DataFrame({"num_hrefs": [0, 1, 0, 1, 0, 1, 0, 1.0], "is_weekend": [0, 1, 0, 1, 0, 1, 0, 1]})
    m = NaiveBayesHonHop(nhom=["num_hrefs"]).fit(X, pd.Series([0, 0, 1, 1, 1, 1, 1, 1]))
    np.testing.assert_allclose(np.exp(m.log_xac_suat(X)[:, 1]), 0.75, atol=1e-13)


# ---------- Hai trường hợp suy biến ----------
def test_moi_bien_gaussian_trung_m3(phan_1):
    H, y, K = phan_1
    a = NaiveBayesHonHop(nhom=list(H)).fit(H, y).log_xac_suat(K)
    np.testing.assert_allclose(a, rg.tao("M3").fit(H, y).log_xac_suat(K), atol=1e-10, rtol=0)


def test_moi_bien_phan_loai_trung_m6(phan_1):
    H, y, K = phan_1
    a = NaiveBayesHonHop(nhom=[]).fit(H, y).log_xac_suat(K)
    b = QuyTrinhPhanLoai("equal_frequency", 10).fit(H, y).log_xac_suat(K)
    np.testing.assert_allclose(a, b, atol=1e-10, rtol=0)


# ---------- Quy tắc phân nhóm ----------
def test_quy_tac_duoi_5_phan_tram():
    """Đúng 5% (5 trong 100 mẫu trùng nhau) thì KHÔNG thuộc nhóm Gaussian; biến 0/1 không bao giờ."""
    x = np.arange(100.0)
    X = pd.DataFrame({"num_hrefs": np.where(x < 4, 0, x), "num_imgs": np.where(x < 5, 0, x),
                      "is_weekend": 0})
    assert nhom_gaussian(X) == ["num_hrefs"]


def test_phan_nhom_chi_dung_phan_hoc(phan_1):
    H, y, K = phan_1
    m = NaiveBayesHonHop().fit(H, y)
    assert len(m.cot_gaussian_) == 20 and len(m.cot_phan_loai_) == 38
    assert set(m.cot_gaussian_) <= set(BIEN_SO)
    m.log_xac_suat(K.assign(num_hrefs=0.0))  # dự đoán không được làm đổi nhóm
    assert m.cot_gaussian_ == nhom_gaussian(H)


def test_mot_lop_bao_loi(phan_1):
    H, y, _ = phan_1
    with pytest.raises(ValueError, match="hai lớp"):
        NaiveBayesHonHop().fit(H, y * 0)


# ---------- Đối chiếu số thăm dò ----------
@pytest.mark.parametrize("ma, so", [("M11", [0.8887, 0.6466, 0.6960]), ("M12", [0.6218, 0.6542, 0.7102])])
def test_khop_so_tham_do(train, ma, so):
    m = chay_cv(*train, rm.TAO[ma]).chi_so.mean()
    assert m[["log_loss", "macro_f1", "roc_auc"]].to_numpy() == pytest.approx(so, abs=6e-5)


# ---------- Đối chứng ----------
def test_doi_chung_cho_dung_xac_suat_cua_thu_vien(phan_1):
    H, y, K = (v.iloc[:1500] for v in phan_1)
    t = TienXuLySo("log1p").fit(H)
    lr = LogisticRegression(max_iter=2000).fit(t.transform(H), y).predict_proba(t.transform(K))
    a = QuyTrinh(TienXuLySo("log1p"), rm.LogisticSklearn()).fit(H, y).log_xac_suat(K)
    np.testing.assert_allclose(np.exp(a), lr, atol=1e-12)
    rf = RandomForestClassifier(20, min_samples_leaf=5, random_state=42).fit(H, y).predict_proba(K)
    b = QuyTrinh(TienXuLySo("goc"), rm.RungNgauNhien(20)).fit(H, y).log_xac_suat(K)
    np.testing.assert_allclose(np.exp(b), rf, atol=1e-12)


# ---------- Tối ưu luân phiên ----------
class HamThu:
    """(a - 1)^2 + (v + 3)^2 + (a - 1)(v + 3)/2, cực tiểu tại a = 1, v = -3."""

    so_lan_goi = 0

    def __call__(self, a, v):
        self.so_lan_goi += 1
        return (a - 1) ** 2 + (v + 3) ** 2 + (a - 1) * (v + 3) / 2


def test_luan_phien_tim_dung_cuc_tieu():
    a, v, vet = rm.toi_uu_luan_phien(HamThu())
    assert (a, v) == (pytest.approx(1, abs=0.02), pytest.approx(-3, abs=0.02))
    assert vet["log_loss"].is_monotonic_decreasing


def test_nghiem_o_bien_duoc_danh_dau():
    assert rm.toi_uu_mot_bien(lambda t: -t, rm.LUOI_ALPHA) == (5.0, -5.0, True)


# Mẫu nhỏ: log-likelihood của Yeo-Johnson bằng -inf ở vài lambda thử, Brent của scipy cảnh báo rồi
# tự chuyển sang bước khoảng vàng; tim_lambda vẫn kiểm tra hội tụ.
@pytest.mark.filterwarnings("ignore:invalid value encountered:RuntimeWarning")
def test_muc_tieu_khop_chay_cv(train):
    """J tính bằng cách ghép hai phần phải bằng Log Loss khi fit lại từ đầu."""
    X, y, _ = train
    X, y = X.iloc[:4000], y.iloc[:4000]
    vt = np.arange(4000)
    fold = [(vt[vt % 2 != k], vt[vt % 2 == k]) for k in (0, 1)]
    J = rm.MucTieu(X, y, fold, chay_cv(X, y, fold, NaiveBayesHonHop).mo_hinh)
    ll = chay_cv(X, y, fold, lambda: NaiveBayesHonHop(100.0, 0.1)).chi_so["log_loss"].mean()
    assert J(2.0, -1.0) == pytest.approx(ll, abs=1e-12)
