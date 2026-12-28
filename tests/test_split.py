"""Kiểm tra file chia đã khóa và cơ chế từ chối trả tập test.

Về tập test, các kiểm tra ở đây chỉ dùng số lượng và chỉ số dòng, không chấm mô hình nào.
Trường hợp "đủ hai điều kiện" chỉ thử hàm kiểm tra quyền, trên một repo giả trong thư mục tạm.
"""

import argparse
import ast
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.model_selection import StratifiedKFold

import data
import split

THAM_DO = Path("/data/tham_do/chi_so_chia.csv")
GOC_CONFIGS = split.THU_MUC_CHIA
TK_DA_LUU = split.THU_MUC_KET_QUA / "thong_ke.csv"
MA_COMMIT = "a" * 40
PHAN_KHOA = ["test", "t1", "t2"]


can_tham_do = pytest.mark.skipif(
    not THAM_DO.exists(), reason="không có bản thăm dò trong /data/tham_do")


@pytest.fixture(scope="module")
def sach():
    return data.doc_sach()


@pytest.fixture(scope="module")
def ngau_nhien():
    return split.doc_file_chia("chia_ngau_nhien.csv")


@pytest.fixture(scope="module")
def thoi_gian():
    return split.doc_file_chia("chia_thoi_gian.csv")


@pytest.fixture(scope="module")
def fold():
    return split.doc_file_chia("fold.csv")


@pytest.fixture
def repo_gia(tmp_path, monkeypatch):
    """Thay repo thật bằng thư mục tạm có .git rỗng, tức là chưa có tag."""
    (tmp_path / ".git" / "refs" / "tags").mkdir(parents=True)
    monkeypatch.setattr(split, "GOC_REPO", tmp_path)
    return tmp_path


def them_tag_roi(repo, ten=split.TAG_KHOA, noi_dung=MA_COMMIT + "\n"):
    (repo / ".git" / "refs" / "tags" / ten).write_text(noi_dung)


def them_tag_packed(repo, ten=split.TAG_KHOA):
    (repo / ".git" / "packed-refs").write_text(
        "# pack-refs with: peeled fully-peeled sorted \n"
        f"{MA_COMMIT} refs/heads/main\n{MA_COMMIT} refs/tags/{ten}\n^{'b' * 40}\n")


# ---------- File chia ----------
def test_sinh_lai_trung_tung_byte(sach):
    for ten, noi_dung in split.tao_file_chia(sach).items():
        assert noi_dung == (split.THU_MUC_CHIA / ten).read_bytes(), ten
        assert b"\r" not in noi_dung


def test_so_luong_ngau_nhien(sach, ngau_nhien):
    assert ngau_nhien["tap"].value_counts().to_dict() == {"train": 31714, "test": 7929}
    assert ngau_nhien["dong_csv"].is_unique
    assert set(ngau_nhien["dong_csv"]) == set(sach.index)


@can_tham_do
def test_trung_ban_tham_do_ca_thu_tu(ngau_nhien):
    pd.testing.assert_frame_equal(ngau_nhien, pd.read_csv(THAM_DO))


def test_phan_tang_giu_ty_le_lop(sach, ngau_nhien):
    """Số bài Popular trong train lệch không quá 1 bài so với tỷ lệ chung."""
    y = data.gan_nhan(sach)
    train = ngau_nhien.loc[ngau_nhien["tap"] == "train", "dong_csv"]
    assert abs(y.loc[train].sum() - y.mean() * len(train)) <= 1


@can_tham_do
def test_fold_trung_cach_chia_cua_ban_tham_do(sach, ngau_nhien, fold):
    """Chia lại đúng như chay_tham_do.py: X, y của train theo thứ tự trong chi_so_chia.csv."""
    tham_do = pd.read_csv(THAM_DO)
    dong = tham_do.loc[tham_do["tap"] == "train", "dong_csv"]
    X, y = data.tach_dac_trung(sach).loc[dong], data.gan_nhan(sach).loc[dong].values
    assert list(fold["dong_csv"]) == list(dong)
    mong_doi = list(StratifiedKFold(5, shuffle=True, random_state=42).split(X, y))
    for (hoc, kd), (hoc_md, kd_md) in zip(split.doc_fold(), mong_doi, strict=True):
        assert np.array_equal(hoc, hoc_md) and np.array_equal(kd, kd_md)


def test_moi_bai_train_nam_trong_dung_mot_fold(fold):
    assert fold["fold"].value_counts().sort_index().to_dict() == {
        0: 6343, 1: 6343, 2: 6343, 3: 6343, 4: 6342}
    dem = np.zeros(len(fold), dtype=int)
    for hoc, kiem_dinh in split.doc_fold():
        assert not np.intersect1d(hoc, kiem_dinh).size
        assert len(hoc) + len(kiem_dinh) == len(fold)
        dem[kiem_dinh] += 1
    assert (dem == 1).all()


def test_thoi_gian(sach, thoi_gian):
    assert thoi_gian["tap"].value_counts().to_dict() == {"cu": 31692, "moi": 7951}
    assert set(thoi_gian["dong_csv"]) == set(sach.index)
    assert (thoi_gian["timedelta"].values == sach.loc[thoi_gian["dong_csv"], "timedelta"].values).all()
    assert thoi_gian["timedelta"].is_monotonic_decreasing
    # Không ngày nào ở cả hai phía
    assert (thoi_gian.groupby("timedelta")["tap"].nunique() == 1).all()
    assert thoi_gian.loc[thoi_gian["tap"] == "cu", "timedelta"].min() == 133
    assert thoi_gian.loc[thoi_gian["tap"] == "moi", "timedelta"].max() == 132


def test_bai_test_ngau_nhien_nam_trong_phan_cu(ngau_nhien, thoi_gian):
    test = set(ngau_nhien.loc[ngau_nhien["tap"] == "test", "dong_csv"])
    cu = set(thoi_gian.loc[thoi_gian["tap"] == "cu", "dong_csv"])
    assert len(test & cu) == 6365


def test_file_chia_bi_sua_thi_dung(tmp_path, monkeypatch):
    noi_dung = (split.THU_MUC_CHIA / "fold.csv").read_bytes()
    (tmp_path / "fold.csv").write_bytes(noi_dung + b"1,0\n")
    monkeypatch.setattr(split, "THU_MUC_CHIA", tmp_path)
    with pytest.raises(ValueError, match="SHA-256"):
        split.doc_fold()


# ---------- Đọc train ----------
def test_mac_dinh_chi_tra_ve_train(ngau_nhien):
    X, y = split.doc_phan()
    train = ngau_nhien.loc[ngau_nhien["tap"] == "train", "dong_csv"]
    assert X.shape == (31714, 58)
    assert list(X.index) == list(y.index) == list(train)
    assert not {"url", "timedelta", "shares"} & set(X.columns)


def test_mo_ta_train_dung_cac_bai_train():
    _, y = split.doc_phan()
    mo_ta = split.doc_mo_ta_train()
    assert list(mo_ta.columns) == ["shares", "timedelta"]
    assert list(mo_ta.index) == list(y.index)
    assert ((mo_ta["shares"] >= data.NGUONG_PHO_BIEN) == (y == 1)).all()


# ---------- Khóa tập test ----------
@pytest.mark.parametrize("phan", PHAN_KHOA)
def test_tu_choi_khi_thieu_co(repo_gia, phan):
    """Có tag nhưng không truyền cờ."""
    them_tag_roi(repo_gia)
    with pytest.raises(PermissionError, match="cho_phep_test"):
        split.doc_phan(phan)


@pytest.mark.parametrize("phan", PHAN_KHOA)
def test_tu_choi_khi_thieu_tag(repo_gia, phan):
    """Có cờ nhưng repo chưa có tag."""
    with pytest.raises(PermissionError, match="khoa-cau-hinh"):
        split.doc_phan(phan, cho_phep_test=True)


@pytest.mark.parametrize("co", [1, "True", None])
def test_co_phai_dung_la_true(repo_gia, co):
    them_tag_roi(repo_gia)
    with pytest.raises(PermissionError):
        split.kiem_tra_quyen("test", cho_phep_test=co)


@pytest.mark.parametrize("them_tag", [them_tag_roi, them_tag_packed])
def test_du_hai_dieu_kien_thi_qua(repo_gia, them_tag):
    assert not split.co_tag_khoa()
    them_tag(repo_gia)
    assert split.co_tag_khoa()
    for phan in PHAN_KHOA:
        split.kiem_tra_quyen(phan, cho_phep_test=True)


def test_ten_tag_gan_giong_khong_duoc_tinh(repo_gia):
    them_tag_roi(repo_gia, "khoa-cau-hinh-thu")
    them_tag_packed(repo_gia, "khoa-cau-hinh-thu")
    assert not split.co_tag_khoa()


def test_file_tag_noi_dung_la_khong_duoc_tinh(repo_gia):
    them_tag_roi(repo_gia, noi_dung="")
    assert not split.co_tag_khoa()


def test_khong_doc_duoc_git_thi_coi_nhu_chua_co_tag(tmp_path):
    assert not split.co_tag_khoa(tmp_path)


def test_phan_la_bi_tu_choi():
    with pytest.raises(ValueError):
        split.doc_phan("tesst")


def test_tham_so_phan_mac_dinh_train():
    p = split.them_tham_so_phan(argparse.ArgumentParser())
    assert p.parse_args([]).phan == "train"
    with pytest.raises(SystemExit):
        p.parse_args(["--phan", "khac"])


@pytest.fixture
def thu_muc_ra(tmp_path, monkeypatch):
    """Cho split.main ghi vào thư mục tạm, không đụng configs/ và results/ thật."""
    monkeypatch.setattr(split, "THU_MUC_CHIA", tmp_path / "configs")
    monkeypatch.setattr(split, "THU_MUC_KET_QUA", tmp_path / "ket_qua")
    monkeypatch.setattr(sys, "argv", ["split.py"])
    return tmp_path


def test_script_khac_ma_bam_thi_khong_ghi(thu_muc_ra, monkeypatch):
    monkeypatch.setattr(split, "SHA256_CHIA", dict.fromkeys(split.SHA256_CHIA, "0" * 64))
    with pytest.raises(SystemExit, match="DỪNG"):
        split.main()
    assert not list(thu_muc_ra.iterdir())


def test_script_ghi_dung_cac_file_da_luu(thu_muc_ra):
    split.main()
    that = {t: (GOC_CONFIGS / t).read_bytes() for t in split.SHA256_CHIA}
    assert {p.name: p.read_bytes() for p in (thu_muc_ra / "configs").iterdir()} == that
    assert (thu_muc_ra / "ket_qua" / "thong_ke.csv").read_bytes() == TK_DA_LUU.read_bytes()


# ---------- Số liệu của report/03 ----------
def test_thong_ke_chia(sach):
    tk = split.thong_ke_chia(sach).set_index("chi_tieu")["gia_tri"].to_dict()
    mong_doi = {
        "so_bai_test_trong_phan_cu": 6365, "so_bai_moi_trong_train": 6387,
        "ngay_url_lech_nho_nhat": 0, "ngay_url_lech_lon_nhat": 5, "so_bai_lech_ngay_url": 9462,
        "ty_le_thu_khop_timedelta": 1, "ngay_url_2014-08-28_so_bai_cu": 55,
        "ngay_url_2014-08-28_so_bai_moi": 29}
    assert {k: float(tk[k]) for k in mong_doi} == mong_doi
    ty_le = {"ty_le_popular_chung": 0.5336, "ty_le_popular_train": 0.5336, "ty_le_popular_cu": 0.547,
             "ty_le_popular_moi": 0.480, "ty_le_lech_ngay_url": 0.239, "ty_le_thu_khop_url": 0.761}
    assert {k: float(tk[k]) for k in ty_le} == pytest.approx(ty_le, abs=5e-4)
    # Chỉ một ngày theo url nằm ở cả hai phía
    assert sum(k.startswith("ngay_url_20") for k in tk) == 2


# ---------- Mã khác không được đọc toàn bộ dữ liệu ----------
HAM_DOC_TOAN_BO = {"doc_goc", "doc_sach", "CSV_GOC"}


def ten_bi_cam(ma_nguon):
    """Các tên cấm xuất hiện trong mã: gọi, truy cập thuộc tính hoặc import (kể cả import *)."""
    thay = set()
    for nut in ast.walk(ast.parse(ma_nguon)):
        if isinstance(nut, ast.Name):
            thay.add(nut.id)
        elif isinstance(nut, ast.Attribute):
            thay.add(nut.attr)
        elif isinstance(nut, ast.ImportFrom):
            thay |= {a.name for a in nut.names}
            if nut.module in ("data", "split") and "*" in thay:
                return {"*"}
    return thay & HAM_DOC_TOAN_BO


@pytest.mark.parametrize("ma, bi_bat", [
    ("import data\ndata.doc_sach()", True), ("from data import doc_goc as f", True),
    ("import split\nsplit.doc_sach()", True), ("from data import *", True),
    ("from split import doc_phan\ndoc_phan()", False)])
def test_bo_quet_bat_dung(ma, bi_bat):
    assert bool(ten_bi_cam(ma)) == bi_bat


def test_chi_data_va_split_doc_toan_bo_du_lieu():
    for tep in (data.GOC_REPO / "src").rglob("*.py"):
        if tep.name not in ("data.py", "split.py"):
            assert not ten_bi_cam(tep.read_text(encoding="utf-8")), tep
