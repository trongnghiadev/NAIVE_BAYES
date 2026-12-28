"""Kiểm tra đọc, làm sạch, gán nhãn. Số kỳ vọng: checklist ngày 2 và mục 3.1, 3.2 của đề cương."""

import re

import pandas as pd
import pytest

import data


@pytest.fixture(scope="module")
def goc():
    return data.doc_goc()


@pytest.fixture(scope="module")
def sach(goc):
    return data.lam_sach(goc)


def bang_nho(**cot):
    """Bảng giả: ba biến tỷ lệ mặc định hợp lệ, ghi đè bằng tham số."""
    n = len(next(iter(cot.values())))
    return pd.DataFrame({c: [0.5] * n for c in data.COT_TY_LE} | cot)


def test_ten_cot_khong_con_khoang_trang(goc):
    assert all(c == c.strip() for c in goc.columns)
    assert list(goc.columns) == list(data.TU_DIEN)


def test_kich_thuoc_o_thieu_dong_trung(goc):
    assert goc.shape == (39644, 61)
    assert goc.isna().sum().sum() == 0
    assert goc.duplicated().sum() == 0


def test_loai_dung_mot_ban_ghi(goc, sach):
    assert list(goc.index.difference(sach.index)) == [31037]
    assert len(sach) == 39643
    # Dòng trước và sau bản ghi bị loại vẫn mang chỉ số cũ
    assert sach.loc[31036, "url"] == goc.loc[31036, "url"]
    assert sach.loc[31038, "url"] == goc.loc[31038, "url"]


def test_lam_sach_giu_bien_0_va_1():
    df = bang_nho(n_unique_tokens=[0.0, 1.0, 1.0001, -0.1, None])
    assert list(data.lam_sach(df).index) == [0, 1]


@pytest.mark.parametrize("cot", data.COT_TY_LE)
def test_lam_sach_xet_ca_ba_bien_ty_le(cot):
    assert list(data.lam_sach(bang_nho(**{cot: [0.5, 2.0]})).index) == [0]


def test_nhan_dung_tai_nguong():
    y = data.gan_nhan(pd.DataFrame({"shares": [1399, 1400, 1401]}))
    assert list(y) == [0, 1, 1]


def test_so_luong_hai_lop(sach):
    assert data.gan_nhan(sach).value_counts().to_dict() == {1: 21153, 0: 18490}


def test_bai_khong_noi_dung_khong_chu_de_tren_toan_bo_du_lieu(goc):
    """Số trong mục 3.2 của đề cương; tính trên 39.643 bài đã làm sạch, không phải trên train."""
    tk = data.thong_ke(goc).set_index("chi_tieu")["gia_tri"]
    assert tk["so_bai_khong_noi_dung"] == 1181
    assert tk["so_bai_khong_chu_de"] == 6134


def test_x_co_58_dac_trung_khong_co_cot_cam(sach):
    X = data.tach_dac_trung(sach)
    assert X.shape == (39643, 58)
    assert not {"url", "timedelta", "shares"} & set(X.columns)
    assert all(pd.api.types.is_numeric_dtype(t) for t in X.dtypes)


def test_gia_tri_am_nhom_tu_khoa(goc):
    kw = goc.filter(regex="^kw_")
    am = (kw < 0).sum()
    assert am[am > 0].to_dict() == {"kw_min_min": 22980, "kw_avg_min": 833, "kw_min_avg": 6}
    assert (kw == -1).sum()[data.COT_KW_CO_AM].to_dict() == {
        "kw_min_min": 22980, "kw_avg_min": 694, "kw_min_avg": 6}


def test_so_cot_moi_nhom():
    dem = pd.Series([nhom for nhom, _ in data.TU_DIEN.values()]).value_counts().to_dict()
    assert dem == {
        "Tiêu đề, nội dung, từ khóa": 7, "Liên kết và đa phương tiện": 4, "Chủ đề": 6,
        "Thống kê từ khóa": 9, "Thống kê bài tham chiếu": 3, "Ngày đăng và cuối tuần": 8,
        "LDA": 5, "Cảm xúc và tính chủ quan": 16, "Không dùng để dự đoán": 2, "Mục tiêu": 1}


def test_tu_dien_khop_file_names(goc):
    """Tên, thứ tự cột và min/max trùng file .names (file này làm tròn 4 chữ số, không có shares)."""
    chu = data.CSV_GOC.with_suffix(".names").read_text(encoding="utf-8")
    ten = re.findall(r"^\s+\d+\. (\w+):", chu.split("7. Attribute Information:")[1], re.M)
    assert ten == list(data.TU_DIEN)

    td = data.tu_dien_du_lieu(goc).set_index("cot")
    assert set(td.index[td["kieu"] == "nhị phân"]) == {
        c for c in ten if c.startswith(("data_channel_is_", "weekday_is_"))} | {"is_weekend"}
    dong = re.findall(r"^\s+(\w+)((?:\s+-?\d+\.\d{4}){4})\s*$", chu, re.M)
    assert [t for t, _ in dong] == [c for c in ten if c not in ("url", "shares")]
    for cot, so in dong:
        nho, lon = map(float, so.split()[:2])
        assert td.loc[cot, "nho_nhat"] == pytest.approx(nho, abs=5.1e-5), cot
        assert td.loc[cot, "lon_nhat"] == pytest.approx(lon, abs=5.1e-5), cot


def test_lam_sach_doi_mien_gia_tri_cua_dung_tam_cot(goc):
    """Ba biến tỷ lệ đổi max, năm biến LDA đổi min; các cột khác giữ nguyên (report/02 mục 5)."""
    td = data.tu_dien_du_lieu(goc).set_index("cot").drop(index="url")
    doi_max = td.index[td["lon_nhat"] != td["lon_nhat_sau_lam_sach"]]
    doi_min = td.index[td["nho_nhat"] != td["nho_nhat_sau_lam_sach"]]
    assert list(doi_max) == data.COT_TY_LE
    assert list(doi_min) == [f"LDA_0{i}" for i in range(5)]
    assert td.loc[doi_min, "nho_nhat"].eq(0).all()
    assert td.loc[doi_min, "nho_nhat_sau_lam_sach"].between(0.0181, 0.0182).all()


def test_csv_khac_ban_goc_thi_dung(tmp_path):
    tep = tmp_path / "sua.csv"
    tep.write_bytes(data.CSV_GOC.read_bytes() + b"\n")
    with pytest.raises(ValueError, match="SHA-256"):
        data.doc_goc(tep)


def test_kw_max_max_khop_max_cac_bai_dang_truoc(goc):
    kw = data.thoi_diem_kw_max_max(goc)
    assert len(kw) == goc["timedelta"].nunique() - 1 == 723
    assert (kw["kw_max_max"] == kw["shares_lon_nhat_truoc_do"]).all()


def test_muc_kw_max_max(goc):
    """11 mức; mức nào cũng xuất hiện đúng một ngày sau khi bài tương ứng được đăng."""
    muc = data.muc_kw_max_max(goc)
    assert len(muc) == 11 and muc["so_ngay"].sum() == 723
    assert (muc["timedelta_bai_co_shares_bang_muc"] - muc["timedelta_bat_dau_xuat_hien"] == 1).all()
    assert muc.iloc[-1].tolist() == [843300, 554, 553, 546]


def test_doi_chieu_shares_tren_bang_nho():
    """Bài cũ (ngày 3) có 100 shares; hai bài sau lần lượt trùng 100, vượt lên 500."""
    df = pd.DataFrame({"timedelta": [3, 2, 1], "shares": [100, 500, 7], "kw_a": [0, 100, 600]})
    assert data.doi_chieu_shares(df).iloc[0].tolist() == ["kw_a", 2, 1, 1, 1]


def test_doi_chieu_shares(goc):
    b = data.doi_chieu_shares(goc).set_index("bien")
    assert len(b) == 12
    assert b.loc["kw_max_max"].tolist() == [39565] * 4
    assert b.loc["kw_min_min"].tolist() == [16585] * 4
    assert b.loc["kw_min_max"].tolist() == [22536, 22536, 22509, 22509]
    assert b.loc["kw_max_min"].tolist() == [38825, 38825, 38714, 38714]
    # Có bài được dẫn không nằm trong CSV
    assert b.loc["self_reference_max_shares"].tolist() == [32469, 32400, 31460, 32228]
    for gia_tri in (173800, 95900):
        assert (goc["self_reference_max_shares"] == gia_tri).any()
        assert not (goc["shares"] == gia_tri).any()


def test_ket_qua_da_luu_con_dung(goc, tmp_path):
    """Các bảng trong results/du_lieu trùng từng byte với bảng sinh lại từ mã hiện tại."""
    for ten, bang in data.bang_ket_qua(goc).items():
        data.ghi_csv(bang, tmp_path / ten)
        assert (tmp_path / ten).read_bytes() == (data.THU_MUC_KET_QUA / ten).read_bytes(), ten
