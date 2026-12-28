"""Kiểm tra số liệu EDA. Số kỳ vọng: checklist ngày 4, tính trên train trừ khi ghi khác."""

import numpy as np
import pandas as pd
import pytest

import data
import eda
import split


@pytest.fixture(scope="module")
def train():
    return *split.doc_phan("train"), split.doc_mo_ta_train()


@pytest.fixture(scope="module")
def bang(train):
    return eda.bang_ket_qua(*train)


@pytest.fixture(scope="module")
def cau_truc(bang):
    return bang["cau_truc"].set_index("chi_tieu")["gia_tri"].astype(float)


def test_so_bien_lech(bang, cau_truc):
    lech = bang["do_lech"]
    assert len(lech) == 58
    assert cau_truc["so_bien_do_lech_tuyet_doi_tren_1"] == 44
    assert cau_truc["so_bien_do_lech_tuyet_doi_tren_1_unpopular"] == 42
    assert cau_truc["so_bien_do_lech_tuyet_doi_tren_1_popular"] == 44


def test_ty_le_cu_moi_trong_train_gan_ty_le_toan_bo(cau_truc):
    """🔢 54,7% và 48,0% là số trên toàn bộ dữ liệu (test_split); phần train phải xấp xỉ."""
    assert cau_truc["ty_le_popular_cu_trong_train"] == pytest.approx(0.547, abs=0.002)
    assert cau_truc["ty_le_popular_moi_trong_train"] == pytest.approx(0.480, abs=0.002)


def test_cau_truc_bien(cau_truc):
    assert cau_truc["so_bai_nhieu_hon_mot_chu_de"] == 0
    assert cau_truc["so_bai_dung_mot_ngay_dang"] == cau_truc["so_bai"] == 31714
    assert cau_truc["so_bai_is_weekend_khac_t7_cn"] == 0
    assert cau_truc["tong_lda_lech_1_lon_nhat"] < 1e-10


def test_ba_cap_tuong_quan_cao_nhat(bang):
    cap = bang["cap_tuong_quan"]
    assert cap["r"].abs().is_monotonic_decreasing
    cao = cap[cap["r"].abs() > 0.9]
    assert {frozenset(c) for c in cao[["bien_1", "bien_2"]].to_numpy()} == {
        frozenset(c) for c in [("kw_max_min", "kw_avg_min"),
                               ("n_non_stop_words", "average_token_length"),
                               ("n_unique_tokens", "n_non_stop_unique_tokens")]}


def test_histogram_du_bai_va_co_bien_1400(train, bang):
    _, y, mo_ta = train
    b = bang["hist_shares"]
    assert b["so_bai"].sum() == len(mo_ta)
    assert b.loc[b["den"] <= 1400, "so_bai"].sum() == (y == 0).sum()
    assert b.loc[b["tu"] >= 1400, "so_bai"].sum() == (y == 1).sum()


@pytest.mark.parametrize("ten", ["popular_theo_chu_de", "popular_theo_ngay", "popular_theo_thang"])
def test_ty_le_theo_nhom_cong_lai_du(train, bang, ten):
    _, y, _ = train
    b = bang[ten]
    assert b["so_bai"].sum() == len(y) and b["so_popular"].sum() == y.sum()
    assert b["ty_le_popular"].between(b["ktc95_duoi"], b["ktc95_tren"]).all()


def test_gop_one_hot():
    X = pd.DataFrame({"a": [1, 0, 0], "b": [0, 1, 0]})
    assert list(eda.gop_one_hot(X, {"a": "A", "b": "B"}, "Khác")) == ["A", "B", "Khác"]
    with pytest.raises(ValueError, match="không thuộc"):
        eda.gop_one_hot(X, {"a": "A", "b": "B"})
    with pytest.raises(ValueError, match="loại trừ"):
        eda.gop_one_hot(X.replace(0, 1), {"a": "A", "b": "B"}, "Khác")


def test_chan_phan_vi():
    X = pd.DataFrame({"x": np.arange(1001.0), "co": [1] + [0] * 1000})
    ra = eda.chan_phan_vi(X)
    assert (ra["x"].min(), ra["x"].max()) == (10, 990)
    assert ra["co"].equals(X["co"])  # nhóm hiếm 0,1% không bị xóa


def test_ket_qua_da_luu_con_dung(bang, tmp_path):
    for ten, b in bang.items():
        data.ghi_csv(b, tmp_path / f"{ten}.csv")
        assert (tmp_path / f"{ten}.csv").read_bytes() == (
            eda.THU_MUC_KET_QUA / f"{ten}.csv").read_bytes(), ten


def test_moi_hinh_co_file(train, bang):
    hinh = eda.ve_tat_ca(bang, train[1])
    eda.plt.close("all")
    assert set(hinh) <= set(bang)  # mỗi hình có bảng số liệu cùng tên
    assert {p.stem for p in eda.THU_MUC_KET_QUA.glob("*.png")} == set(hinh)
