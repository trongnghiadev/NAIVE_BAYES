"""Kiểm tra Naive Bayes có trọng số, Multinomial NB trên tiêu đề và chống rò rỉ."""

import numpy as np
import pandas as pd
import pytest
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB

import split
import weighted_nb as wn
from calibration import MoHinhHieuChinh
from categorical_nb import QuyTrinhPhanLoai


@pytest.fixture(scope="module")
def train():
    X, y = split.doc_phan("train")
    return X, y, wn.doc_tieu_de_train()


@pytest.fixture(scope="module")
def ry():
    g = np.random.default_rng(1)
    R = g.normal(size=(4000, 4))
    R[:, 3] = R[:, 0]  # đặc trưng lặp: trọng số đúng phải chia đôi
    z = R[:, 0] + 0.5 * R[:, 1] - 0.3
    return R, (g.random(4000) < 1 / (1 + np.exp(-z))).astype(int)


# ---------- Trọng số ----------
def test_newton_khop_sklearn(ry):
    """goc = 0 thì J là hồi quy logistic phạt L2 với C = 1 / (lam n)."""
    R, y = ry
    w, b, _ = wn.hoc_trong_so(R, y, 1e-3, 0.0)
    m = LogisticRegression(C=1 / (1e-3 * len(y)), tol=1e-12, max_iter=5000).fit(R, y)
    np.testing.assert_allclose(np.append(w, b), np.append(m.coef_[0], m.intercept_), atol=1e-5)


def test_dac_trung_lap_chia_doi_trong_so(ry):
    w, _, _ = wn.hoc_trong_so(*ry, 1e-4, 0.5)
    assert w[0] == pytest.approx(w[3], abs=1e-8) and w[0] + w[3] == pytest.approx(1, abs=0.1)
    assert abs(w[2]) < 0.1


def test_phat_lon_thi_ve_goc_va_gradient_bang_0(ry):
    R, y = ry
    np.testing.assert_allclose(wn.hoc_trong_so(R, y, 1e6, 0.26)[0], 0.26, atol=1e-5)
    w, b, _ = wn.hoc_trong_so(R, y, 0.01, 0.26)
    f, e = wn.muc_tieu(R, y, w, b, 0.01, 0.26), 1e-3
    assert all(wn.muc_tieu(R, y, w + d, b, 0.01, 0.26) > f for i in range(4) for d in (e * np.eye(4)[i], -e * np.eye(4)[i]))


@pytest.mark.parametrize("lam", [0, -1, np.nan, np.inf])
def test_lam_sai(ry, lam):
    with pytest.raises(ValueError):
        wn.hoc_trong_so(*ry, lam, 0)


# ---------- Tiêu đề ----------
def test_tach_tu_bo_ngay_thang():
    assert wn.tach_tu("http://mashable.com/2013/01/07/amazon-Instant-video2/") == ["amazon", "instant", "video2"]


def test_tieu_de_tinh_tay():
    """V = 2 (a, b); từ hiếm c bị bỏ. Lớp 1: a 3 lần, b 1; lớp 0: a 1, b 2."""
    tu = pd.Series([["a", "a", "b"], ["a"], ["a", "b"], ["b", "c"]], index=[9, 5, 7, 1])
    m = wn.TieuDeNB(1, 2).fit(tu, [1, 1, 0, 0])
    np.testing.assert_allclose(m.r_[["a", "b"]], [np.log(4 / 6) - np.log(2 / 5), np.log(2 / 6) - np.log(3 / 5)])
    assert m.ty_so([["a", "b", "b", "c", "la"], []]).tolist() == pytest.approx([m.r_["a"] + 2 * m.r_["b"], 0])


def test_tieu_de_khop_sklearn(train):
    _, y, tu = train
    tu, y = tu.iloc[:4000], y.iloc[:4000]
    dem = CountVectorizer(analyzer=lambda d: d, min_df=5)
    M = MultinomialNB(alpha=1).fit(dem.fit_transform(tu[:3000]), y[:3000])
    lp = M.predict_joint_log_proba(dem.transform(tu[3000:]))
    np.testing.assert_allclose(wn.TieuDeNB().fit(tu[:3000], y[:3000]).ty_so(tu[3000:]),
                               lp[:, 1] - lp[:, 0] - np.subtract(*M.class_log_prior_[::-1]), atol=1e-9)


def test_tieu_de_chi_cua_train(train):
    X, _, tu = train
    assert tu.index.equals(X.index) and len(tu) == 31714


# ---------- Mô hình ----------
def test_tat_ca_hai_cai_tien_la_mo_hinh_cu(train):
    X, y, _ = train
    H, K = X.iloc[:4000], X.iloc[4000:5000]
    cu = MoHinhHieuChinh(lambda: QuyTrinhPhanLoai("equal_frequency", 10)).fit(H, y.iloc[:4000])
    np.testing.assert_allclose(wn.NBCaiTien().fit(H, y.iloc[:4000]).log_xac_suat(K), cu.log_xac_suat(K), atol=1e-9)


def test_khong_ro_ri(train):
    """Phần chấm không nằm trong dữ liệu đưa vào fit: phá nhãn, đặc trưng, tiêu đề của nó không đổi tham số."""
    X, y, tu = train
    X, y, tu = X.iloc[:3000], y.iloc[:3000], tu.iloc[:3000]
    a = wn.NBCaiTien(True, tu, (1e-3, 1e-1)).fit(X.iloc[:2400], y.iloc[:2400])
    hong = tu.copy()
    hong.iloc[2400:] = [["rac"]] * 600
    b = wn.NBCaiTien(True, hong, (1e-3, 1e-1)).fit(X.iloc[:2400], y.iloc[:2400])
    np.testing.assert_array_equal(a.w_, b.w_)
    assert (a.T_, a.lam_, a.b_) == (b.T_, b.lam_, b.b_) and "rac" not in b.nen_[1].r_
    assert len(a.w_) == len(a.cot_) == 59


def test_diem_hoc_trong_so_la_ngoai_fold(train, monkeypatch):
    """Mỗi lần tính r để học w, mô hình nền chưa từng thấy bài được tính."""
    X, y, tu = (v.iloc[:1500] for v in train)
    goc_hoc, goc_ty = wn.NBCaiTien._hoc_nen, wn.NBCaiTien._ty_so
    thay = {}

    def hoc(self, X, y):
        m = goc_hoc(self, X, y)
        thay[id(m[0])] = (m, set(X.index))
        return m

    def ty(self, nen, X):
        assert not thay[id(nen[0])][1] & set(X.index)
        return goc_ty(self, nen, X)

    monkeypatch.setattr(wn.NBCaiTien, "_hoc_nen", hoc)
    monkeypatch.setattr(wn.NBCaiTien, "_ty_so", ty)
    m = wn.NBCaiTien(True, tu, (1e-2,)).fit(X.iloc[:1200], y.iloc[:1200])
    m.log_xac_suat(X.iloc[1200:])
    assert len(thay) == 6


# ---------- Chọn lam theo thời gian ----------
def test_chon_lam_theo_thoi_gian_chi_cham_bai_moi_hon(train, monkeypatch):
    """Khi chọn lam, bài được chấm luôn mới hơn mọi bài đã học (timedelta nhỏ hơn), và đều thuộc phần học."""
    X, y = train[0].iloc[:3000], train[1].iloc[:3000]
    ngay = split.doc_mo_ta_train()["timedelta"]
    lan, goc = [], wn.NBCaiTien._ngoai_fold
    goc_ty = wn.NBCaiTien._ty_so
    monkeypatch.setattr(wn.NBCaiTien, "_ngoai_fold", lambda self, X, y: (lan.append([set(X.index), []]), goc(self, X, y))[1])
    monkeypatch.setattr(wn.NBCaiTien, "_ty_so", lambda self, nen, X: (lan[-1][1].append(set(X.index)), goc_ty(self, nen, X))[1])
    m = wn.NBCaiTien(True, luoi=(1e-3, 1e-1), ngay=ngay).fit(X.iloc[:2400], y.iloc[:2400])
    hoc = set(X.index[:2400])
    assert len(lan) == wn.SO_KHOI_TRONG and lan[0][0] == hoc  # lần đầu: toàn phần học; sau đó: các khối cũ dần rộng ra
    cham = set()
    for cu, goi in lan[1:]:
        moi = goi[-1]  # lời gọi cuối sau 5 fold trong là khối mới hơn
        assert cu < hoc and moi < hoc and ngay.loc[list(moi)].max() < ngay.loc[list(cu)].min()
        assert not cham & moi
        cham |= moi
    assert len(goi) == 6 and m.lam_ in (1e-3, 1e-1) and len(m.J_lam_) == 2


def test_chon_lam_theo_thoi_gian_khong_nhin_phan_cham(train):
    X, y = train[0].iloc[:3000], train[1].iloc[:3000]
    ngay = split.doc_mo_ta_train()["timedelta"]
    hong = ngay.copy()
    hong.loc[X.index[2400:]] = -1
    a, b = (wn.NBCaiTien(True, luoi=(1e-3, 1e-1), ngay=n).fit(X.iloc[:2400], y.iloc[:2400]) for n in (ngay, hong))
    np.testing.assert_array_equal(a.w_, b.w_)
    np.testing.assert_array_equal(a.J_lam_, b.J_lam_)
