"""Kiểm tra rời rạc hóa: ví dụ nhỏ, đối chiếu KBinsDiscretizer, K_i thực tế, chống rò rỉ."""

import warnings

import numpy as np
import pandas as pd
import pytest
from sklearn.naive_bayes import CategoricalNB
from sklearn.preprocessing import KBinsDiscretizer

import data
import discretization as rr
import split
from feature_sets import tao_bo
from preprocessing import BIEN_SO


@pytest.fixture(scope="module")
def X():
    return split.doc_phan("train")[0]


@pytest.fixture(scope="module")
def fold():
    return split.doc_fold()


def ma(hoc, moi, kieu, b):
    """Rời rạc hóa một biến, dùng tên một biến số có thật."""
    bo = rr.RoiRac(kieu, b).fit(pd.DataFrame({"num_hrefs": hoc}))
    return bo, bo.transform(pd.DataFrame({"num_hrefs": moi}))["num_hrefs"].tolist()


# ---------- Ví dụ nhỏ ----------
def test_equal_width_quy_uoc_bien():
    """[0, 9] chia 3: biên 3 và 6. Khoảng chứa biên trái; ngoài miền vào khoảng biên."""
    bo, m = ma([0, 1, 9], [0, 2.9, 3, 5.9, 6, 9, -100, 100], "equal_width", 3)
    assert bo.bien_["num_hrefs"].tolist() == [3, 6]
    assert m == [0, 0, 1, 1, 2, 2, 0, 2]


def test_equal_frequency_tinh_tay():
    """1..10 chia 5: n*p nguyên nên biên là trung bình hai giá trị kề: 2,5; 4,5; 6,5; 8,5."""
    bo, m = ma(range(1, 11), range(1, 11), "equal_frequency", 5)
    assert bo.bien_["num_hrefs"].tolist() == [2.5, 4.5, 6.5, 8.5]
    assert m == [0, 0, 1, 1, 2, 2, 3, 3, 4, 4]


def test_gop_bien_trung():
    """6 trong 10 giá trị là 0: các phân vị 0; 0; 0; 0,5; 2,5; 4 còn 4 biên, tức 3 khoảng."""
    x = [0] * 6 + [1, 2, 3, 4]
    bo, m = ma(x, x, "equal_frequency", 5)
    assert bo.k_["num_hrefs"] == 3
    assert bo.bien_["num_hrefs"].tolist() == [0.5, 2.5]
    assert m == [0] * 6 + [1, 1, 2, 2]


@pytest.mark.parametrize("kieu", rr.KIEU)
def test_bien_hang_con_mot_khoang(kieu):
    bo, m = ma([0.1] * 50, [0.1, -5, 7], kieu, 10)
    assert bo.k_["num_hrefs"] == 1 and m == [0, 0, 0]


def test_dau_vao_sai():
    with pytest.raises(ValueError, match="không hợp lệ"):
        rr.RoiRac("kmeans", 5)
    with pytest.raises(ValueError, match="thiếu"):
        ma([1, 2, np.nan], [1], "equal_width", 3)
    bo = rr.RoiRac("equal_width", 3).fit(pd.DataFrame({"chu_de": [0, 1]}))
    with pytest.raises(ValueError, match="chu_de"):
        bo.transform(pd.DataFrame({"chu_de": [7]}))


# ---------- Dữ liệu thật ----------
@pytest.mark.parametrize("kieu, strategy", [("equal_width", "uniform"), ("equal_frequency", "quantile")])
@pytest.mark.parametrize("b", rr.SO_KHOANG)
def test_khop_kbins(X, fold, kieu, strategy, b):
    """Trùng KBinsDiscretizer ở mọi ô, cả phần học lẫn kiểm định, và cùng số khoảng thực tế."""
    hoc, kd = (X.iloc[v] for v in fold[0])
    bo = rr.RoiRac(kieu, b).fit(hoc)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # scikit-learn cảnh báo khi gộp biên trùng
        sk = KBinsDiscretizer(b, encode="ordinal", strategy=strategy,
                              quantile_method="averaged_inverted_cdf").fit(hoc[BIEN_SO])
    assert bo.k_[BIEN_SO].tolist() == sk.n_bins_.tolist()
    for phan in (hoc, kd):
        assert (bo.transform(phan)[BIEN_SO].to_numpy() == sk.transform(phan[BIEN_SO])).all()


def test_so_doi_chieu_equal_frequency_10(X, fold):
    """🔢 Fold 1: 21 biến dưới 10 khoảng; chỉ n_non_stop_words còn 1 khoảng."""
    k = rr.RoiRac("equal_frequency", 10).fit(X.iloc[fold[0][0]]).k_[BIEN_SO]
    assert (k < 10).sum() == 21
    assert k.index[k == 1].tolist() == ["n_non_stop_words"]
    assert k.sum() == 355


@pytest.mark.parametrize("ten, so_chieu", [("FS0", 58), ("FS1", 62), ("FS2", 47)])
@pytest.mark.parametrize("kieu", rr.KIEU)
def test_ma_nam_trong_k_i(X, fold, ten, so_chieu, kieu):
    """Mọi mã, kể cả ở phần kiểm định, nằm trong 0..K_i-1; K theo đúng thứ tự cột."""
    B = tao_bo(X, ten)
    for hoc, kd in fold:
        bo = rr.RoiRac(kieu, 10).fit(B.iloc[hoc])
        M = bo.transform(B.iloc[kd])
        assert list(M.columns) == list(bo.k_.index) == list(B.columns) and len(bo.k_) == so_chieu
        assert ((M >= 0) & (M < bo.k_)).all(axis=None)
    nhi_phan = [c for c in B if c not in BIEN_SO and c not in rr.SO_NHOM]
    assert (bo.k_[nhi_phan] == 2).all()
    assert ten != "FS2" or (bo.k_[["chu_de", "ngay_dang"]] == 7).all()


def test_bien_mot_khoang_khong_dong_gop_thong_tin(X, fold):
    """K = 1 thì P(x|c) = (N_c + a) / (N_c + a) = 1 ở cả hai lớp: log bằng 0, không đổi điểm."""
    y = split.doc_phan("train")[1]
    hoc, _ = fold[0]
    bo = rr.RoiRac("equal_frequency", 10)
    M = bo.fit_transform(X.iloc[hoc])
    nb = CategoricalNB(min_categories=bo.k_.to_numpy()).fit(M, y.iloc[hoc])
    log_p = nb.feature_log_prob_[list(M.columns).index("n_non_stop_words")]
    assert log_p.shape == (2, 1) and np.abs(log_p).max() < 1e-12


@pytest.mark.parametrize("kieu", rr.KIEU)
def test_sua_fold_kiem_dinh_khong_doi_bien(X, fold, kieu):
    hoc, kd = fold[0]
    goc = rr.RoiRac(kieu, 10).fit(X.iloc[hoc])
    sua = X.astype(float)
    sua.iloc[kd, [X.columns.get_loc(c) for c in BIEN_SO]] *= 100
    bo = rr.RoiRac(kieu, 10).fit(sua.iloc[hoc])
    bo.transform(sua.iloc[kd])
    assert bo.k_.equals(goc.k_)
    assert all(np.array_equal(bo.bien_[c], goc.bien_[c]) for c in BIEN_SO)
    # Đối chứng: sửa phần học thì biên phải đổi
    sua.iloc[hoc[:3000], X.columns.get_loc("LDA_00")] = 5
    assert not np.array_equal(rr.RoiRac(kieu, 10).fit(sua.iloc[hoc]).bien_["LDA_00"], goc.bien_["LDA_00"])


def test_ket_qua_da_luu_con_dung(X, fold, tmp_path):
    for ten, bang in rr.bang_ket_qua(X, fold).items():
        data.ghi_csv(bang, tmp_path / ten)
        assert (tmp_path / ten).read_bytes() == (rr.THU_MUC_KET_QUA / ten).read_bytes(), ten
