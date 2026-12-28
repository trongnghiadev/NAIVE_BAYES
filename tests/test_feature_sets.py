"""Kiểm tra ba bộ đặc trưng FS0, FS1, FS2 trên train."""

import pandas as pd
import pytest

import feature_sets as fs
import split


@pytest.fixture(scope="module")
def X():
    return split.doc_phan("train")[0]


def test_fs0_la_58_dac_trung_goc(X):
    bo = fs.tao_bo(X)
    pd.testing.assert_frame_equal(bo, X)
    assert bo.shape[1] == 58


def test_fs1(X):
    bo = fs.tao_bo(X, "FS1")
    assert bo.shape[1] == 62
    pd.testing.assert_frame_equal(bo[X.columns], X)  # giá trị gốc giữ nguyên
    assert ((bo["has_content"] == 0) == (X["n_tokens_content"] == 0)).all()
    assert (bo["has_content"] == 0).sum() == 940
    for c, co in fs.CO_MA_AM.items():
        assert ((bo[co] == 1) == (X[c] < 0)).all()
    # Cờ tính cả các giá trị âm lẻ của kw_avg_min, không chỉ -1
    assert bo["am_kw_avg_min"].sum() > (X["kw_avg_min"] == -1).sum()


def test_co_kw_min_min_gan_trung_khoang_dau(X):
    """Số trong report/06: khoảng [-1, 4) của equal-frequency 10 chỉ có 63 bài không mang mã -1."""
    khoang_dau = X["kw_min_min"] < 4
    assert (khoang_dau & (X["kw_min_min"] != -1)).sum() == 63


def test_fs2_dung_47_cot(X):
    bo = fs.tao_bo(X, "FS2")
    bo_di = {"is_weekend", *fs.BIEN_TRUNG, *fs.COT_CHU_DE, *fs.COT_NGAY}
    assert len(bo_di) == 1 + 3 + 6 + 7
    assert set(bo) == set(fs.tao_bo(X, "FS1")) - bo_di | {"chu_de", "ngay_dang"}
    assert bo.shape[1] == 62 - 17 + 2 == 47


def test_fs2_khong_mat_thong_tin_chu_de_va_ngay(X):
    """Dựng lại được 14 cột 0/1 từ hai cột gộp."""
    bo = fs.tao_bo(X, "FS2")
    for i, c in enumerate(fs.COT_CHU_DE, 1):
        assert ((bo["chu_de"] == i) == (X[c] == 1)).all()
    for i, c in enumerate(fs.COT_NGAY):
        assert ((bo["ngay_dang"] == i) == (X[c] == 1)).all()
    assert ((bo["ngay_dang"] >= 5) == (X["is_weekend"] == 1)).all()
    assert (bo["chu_de"] == 0).sum() == 4880
    assert set(bo["chu_de"]) == set(bo["ngay_dang"]) == set(range(7))


def test_quy_tac_bien_trung_on_dinh_tren_moi_fold(X):
    """Danh sách cố định trùng với kết quả của quy tắc trên train và phần học của từng fold."""
    assert fs.chon_bien_trung(X) == fs.BIEN_TRUNG
    for hoc, _ in split.doc_fold():
        assert fs.chon_bien_trung(X.iloc[hoc]) == fs.BIEN_TRUNG


def test_khong_co_cot_cam(X):
    for ten in ("FS0", "FS1", "FS2"):
        assert not {"url", "timedelta", "shares", "y"} & set(fs.tao_bo(X, ten))


def test_tinh_rieng_tung_bai(X):
    """Kết quả của một bài không đổi khi các bài khác đổi: không có gì phải fit."""
    for ten in ("FS1", "FS2"):
        pd.testing.assert_frame_equal(fs.tao_bo(X.iloc[5:8], ten), fs.tao_bo(X, ten).iloc[5:8])


def test_du_lieu_sai_cau_truc_bi_tu_choi(X):
    hai_chu_de = X.iloc[:1].assign(data_channel_is_bus=1, data_channel_is_tech=1)
    with pytest.raises(ValueError, match="loại trừ"):
        fs.tao_bo(hai_chu_de, "FS2")
    sai_cuoi_tuan = X.iloc[:1].assign(is_weekend=1 - X.iloc[0]["is_weekend"])
    with pytest.raises(ValueError, match="is_weekend"):
        fs.tao_bo(sai_cuoi_tuan, "FS2")
    khong_ngay = X.iloc[:1].assign(**dict.fromkeys(fs.COT_NGAY, 0))
    with pytest.raises(ValueError, match="ngày đăng"):
        fs.tao_bo(khong_ngay, "FS2")
    with pytest.raises(ValueError, match="FS3"):
        fs.tao_bo(X, "FS3")
