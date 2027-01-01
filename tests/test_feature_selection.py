"""Kiểm tra Mutual Information, mRMR và quy trình chọn biến trong từng fold."""

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import mutual_info_score

import feature_selection as fs
import split
from categorical_nb import QuyTrinhPhanLoai


@pytest.fixture(scope="module")
def phan_1():
    X, y = split.doc_phan("train")
    hoc, kd = split.doc_fold()[0]
    return X.iloc[hoc], y.iloc[hoc], X.iloc[kd]


def test_mi_tinh_tay():
    """Nhật ký ngày 17. X = Y: I = ln 2. Độc lập: I = 0. Bảng [[3,1],[1,3]]/8: I = 0,75 ln 1,5 + 0,25 ln 0,5."""
    assert fs.mi_tu_bang_dem([[2, 0], [0, 2]]) == pytest.approx(np.log(2))
    assert fs.mi_tu_bang_dem([[1, 1], [1, 1]]) == 0
    assert fs.mi_tu_bang_dem([[3, 1], [1, 3]]) == pytest.approx(0.75 * np.log(1.5) + 0.25 * np.log(0.5))


def test_khop_scikit_learn():
    g = np.random.default_rng(0)
    k = [2, 5, 1, 7]  # có biến chỉ một khoảng
    M = np.column_stack([g.integers(0, v, 800) for v in k])
    M[:, 1] = (M[:, 1] + M[:, 0]) % 5
    y = (M[:, 1] > g.integers(0, 5, 800)).astype(int)
    np.testing.assert_allclose(fs.mi_voi_nhan(M, k, y), [mutual_info_score(M[:, i], y) for i in range(4)], atol=1e-13)
    np.testing.assert_allclose(fs.mi_giua_bien(M, k), [[mutual_info_score(M[:, i], M[:, j]) for j in range(4)]
                                                       for i in range(4)], atol=1e-13)


def test_mrmr_tranh_bien_lap():
    """Biến 1 là bản sao của biến 0. MI xếp nó thứ hai, mRMR đẩy xuống cuối."""
    lq = np.array([0.30, 0.30, 0.10])
    tl = np.array([[0.69, 0.69, 0.0], [0.69, 0.69, 0.0], [0.0, 0.0, 0.69]])
    assert list(np.argsort(-lq, kind="stable")) == [0, 1, 2]
    assert list(fs.thu_tu_mrmr(lq, tl)) == [0, 2, 1]


def test_chon_du_bien_trung_mo_hinh_goc(phan_1):
    H, y, K = phan_1
    for cach in fs.CACH_CHON:
        a = fs.QuyTrinhChonBien(58, "equal_frequency", 3, 10.0, cach).fit(H, y).log_xac_suat(K)
        np.testing.assert_array_equal(a, QuyTrinhPhanLoai("equal_frequency", 3, 10.0).fit(H, y).log_xac_suat(K))


def test_xep_hang_chi_dung_phan_hoc(phan_1):
    """Quy trình nhận đúng phần học: tên biến chọn trùng với xếp hạng tính riêng trên phần học đó."""
    H, y, K = phan_1
    H, y = H.iloc[:5000], y.iloc[:5000]
    m = fs.QuyTrinhChonBien(10, "equal_frequency", 10).fit(H, y)
    assert set(m.cot_) == set(fs.xep_hang(H, y, "equal_frequency", 10)[:10]) and len(m.cot_) == 10
    assert m.cot_ == [c for c in H if c in m.cot_]
    truoc = list(m.cot_)
    m.log_xac_suat(K)
    assert m.cot_ == truoc


def test_cach_khong_hop_le(phan_1):
    with pytest.raises(ValueError):
        fs.xep_hang(phan_1[0].iloc[:50], phan_1[1].iloc[:50], "equal_frequency", 3, "khac")
