"""Kiểm tra chuẩn hóa, Log1p, Yeo-Johnson: tính tay, đối chiếu scikit-learn, chống rò rỉ."""

import math

import mpmath
import numpy as np
import pandas as pd
import pytest
from sklearn.preprocessing import PowerTransformer, StandardScaler

import data
import preprocessing as tx
import split


@pytest.fixture(scope="module")
def train():
    return split.doc_phan("train")


@pytest.fixture(scope="module")
def fold0():
    return split.doc_fold()[0]


# ---------- Danh sách biến ----------
def test_nhom_bien(train):
    X, _ = train
    assert len(tx.BIEN_SO) == 44 and len(tx.BIEN_LOG1P) == len(set(tx.BIEN_LOG1P)) == 14
    assert set(tx.BIEN_LOG1P) <= set(tx.BIEN_SO)
    con_lai = [c for c in X if c not in tx.BIEN_SO]
    assert len(con_lai) == 14 and X[con_lai].isin([0, 1]).all(axis=None)


def test_log1p_khong_co_bien_am(train):
    X, _ = train
    assert not set(tx.BIEN_LOG1P) & set(data.COT_KW_CO_AM)
    assert (X[tx.BIEN_LOG1P] >= 0).all(axis=None)
    with pytest.raises(ValueError, match="kw_min_min"):
        tx.log1p_khong_am(X[["num_hrefs", "kw_min_min"]])


# ---------- Hàm Yeo-Johnson ----------
def test_tinh_tay():
    """Bản tính tay trong nhật ký ngày 5: lambda = 0,5 với x = 3, 0, -2."""
    # x = 3:  (4^0,5 - 1) / 0,5 = 2
    # x = 0:  (1^0,5 - 1) / 0,5 = 0
    # x = -2: -((3)^1,5 - 1) / 1,5 = -(5,196152 - 1) / 1,5 = -2,797435
    assert tx.yeo_johnson([3, 0, -2], 0.5) == pytest.approx([2, 0, -2.797435], abs=1e-6)


def test_hai_nhanh_log():
    assert tx.yeo_johnson([3, 0], 0.0) == pytest.approx([math.log(4), 0], abs=1e-15)
    assert tx.yeo_johnson([-2], 2.0) == pytest.approx([-math.log(3)], abs=1e-15)


def test_lambda_1_la_dong_nhat():
    x = np.array([-5.0, -0.3, 0, 0.2, 7])
    assert tx.yeo_johnson(x, 1.0) == pytest.approx(x, abs=1e-14)


@pytest.mark.parametrize("lech", [0, 1e-18, 1e-12, 1e-8, -1e-8, 1e-3])
@pytest.mark.parametrize("x, tam", [(2.5, 0), (1e-9, 0), (-2.5, 2), (-1e-9, 2)])
def test_gan_0_va_2_so_voi_mpmath(x, tam, lech):
    """Quanh lambda = 0 và 2, công thức viết thẳng mất chữ số; bản expm1 phải đúng tới ~1e-15."""
    lam = tam + lech
    with mpmath.workdps(60):
        mu = mpmath.mpf(lam) if x >= 0 else 2 - mpmath.mpf(lam)
        u = mpmath.log(1 + abs(mpmath.mpf(x)))
        dung = (u if mu == 0 else (mpmath.exp(mu * u) - 1) / mu) * (1 if x >= 0 else -1)
    assert tx.yeo_johnson([x], lam)[0] == pytest.approx(float(dung), rel=5e-15)


def test_cong_thuc_viet_thang_mat_chu_so():
    """Lý do dùng expm1: ở lambda = 1e-12, công thức viết thẳng sai khoảng 1e-4."""
    lam, dung = 1e-12, math.log1p(2.5)
    assert abs(((1 + 2.5) ** lam - 1) / lam - dung) > 1e-6
    assert abs(tx.yeo_johnson([2.5], lam)[0] - dung) < 1e-11


# ---------- Tìm lambda ----------
def test_khop_power_transformer(train, fold0):
    """Lambda và giá trị biến đổi (đã chuẩn hóa) của cả 44 biến, gồm phần kiểm định."""
    X, _ = train
    hoc, kd = (X[tx.BIEN_SO].iloc[v] for v in fold0)
    ta, sk = tx.TienXuLySo("yeo_johnson").fit(hoc), PowerTransformer().fit(hoc)
    assert ta.yeo_johnson_.lambda_.to_numpy() == pytest.approx(sk.lambdas_, rel=1e-6, abs=1e-6)
    for phan in (hoc, kd):
        assert np.abs(ta.transform(phan) - sk.transform(phan)).max(axis=None) < 1e-5


@pytest.mark.parametrize("bien", ["num_hrefs", "kw_avg_min", "n_non_stop_words",
                                  "global_rate_negative_words", "kw_max_max"])
def test_lambda_khong_kem_luoi(train, bien):
    """Không điểm nào trên lưới 201 điểm của cả khoảng tìm kiếm có log-likelihood cao hơn."""
    x = train[0][bien].to_numpy(dtype=float)
    lam, _ = tx.tim_lambda(x)
    luoi = [tx.log_hop_ly(t, x) for t in np.linspace(*tx.khoang_lambda(x), 201)]
    assert tx.log_hop_ly(lam, x) >= max(luoi)


def test_log_hop_ly_khop_dinh_nghia():
    """Tính lại từ mật độ chuẩn và đạo hàm số của T, không dùng công thức rút gọn."""
    x, lam, h = np.array([-2.0, -0.5, 0.3, 1.0, 4.0]), 0.7, 1e-6
    t = tx.yeo_johnson(x, lam)
    dao_ham = (tx.yeo_johnson(x + h, lam) - tx.yeo_johnson(x - h, lam)) / (2 * h)
    day_du = np.sum(-0.5 * np.log(2 * np.pi * t.var()) - 0.5 * (t - t.mean()) ** 2 / t.var()
                    + np.log(dao_ham))
    hang_so = -0.5 * len(x) * (np.log(2 * np.pi) + 1)
    assert tx.log_hop_ly(lam, x) + hang_so == pytest.approx(day_du, abs=1e-7)


@pytest.mark.parametrize("gia_tri", [0.0, 0.1, -7.3, 1e6])
def test_bien_hang(gia_tri):
    x = np.full(1000, gia_tri)
    assert tx.tim_lambda(x) == (1.0, 0)
    X = pd.DataFrame({"kw_avg_avg": x})
    bo = tx.TienXuLySo("yeo_johnson").fit(X)
    assert bo.chuan_hoa_.hang_ == ["kw_avg_avg"]
    assert np.abs(bo.transform(X)).max(axis=None) < 1e-9


def test_dau_vao_khong_huu_han_bi_tu_choi():
    with pytest.raises(ValueError, match="hữu hạn"):
        tx.tim_lambda([1.0, np.nan, 2.0])
    with pytest.raises(ValueError, match="quá lớn"):
        tx.khoang_lambda(np.array([-1e305, 1e305]))


def test_tran_so_khi_transform_thi_bao_loi():
    """Lambda lớn cộng với giá trị kiểm định vượt xa miền đã học: báo lỗi, không trả về inf."""
    X = pd.DataFrame({"a": np.r_[np.zeros(50), 1 - np.linspace(0, 1e-6, 950)]})
    bo = tx.YeoJohnson().fit(X)
    assert bo.lambda_["a"] > 10
    with pytest.raises(OverflowError, match="a"):
        bo.transform(pd.DataFrame({"a": [1e200]}))


# ---------- Chuẩn hóa và bộ tiền xử lý ----------
def test_chuan_hoa_khop_sklearn(train, fold0):
    X, _ = train
    hoc, kd = (X[tx.BIEN_SO].iloc[v] for v in fold0)
    ta, sk = tx.ChuanHoa().fit(hoc), StandardScaler().fit(hoc)
    assert ta.transform(kd).to_numpy() == pytest.approx(sk.transform(kd), abs=1e-9)
    z = ta.transform(hoc)
    assert z.mean().to_numpy() == pytest.approx(0, abs=1e-9)
    assert z.std(ddof=0).to_numpy() == pytest.approx(1)


def test_chuan_hoa_bien_hang_khong_chia_cho_0():
    X = pd.DataFrame({"a": [0.1] * 7, "b": range(7)})
    bo = tx.ChuanHoa().fit(X)
    assert bo.hang_ == ["a"]
    moi = bo.transform(pd.DataFrame({"a": [0.1, 2.1], "b": [3, 3]}))
    assert moi["a"].tolist() == pytest.approx([0, 2])  # chỉ trừ trung bình


@pytest.mark.parametrize("kieu", tx.TienXuLySo.KIEU)
def test_giu_cot_va_bien_nhi_phan(train, fold0, kieu):
    X, _ = train
    hoc, kd = (X.iloc[v] for v in fold0)
    ra = tx.TienXuLySo(kieu).fit(hoc).transform(kd)
    assert list(ra.columns) == list(X.columns) and ra.index.equals(kd.index)
    assert np.isfinite(ra.to_numpy()).all()
    nhi_phan = [c for c in X if c not in tx.BIEN_SO]
    pd.testing.assert_frame_equal(ra[nhi_phan], kd[nhi_phan])


def test_m2_la_log1p_roi_chuan_hoa(train, fold0):
    X, _ = train
    hoc, kd = (X.iloc[v] for v in fold0)
    ra = tx.TienXuLySo("log1p").fit(hoc).transform(kd)
    for c, f in (("num_hrefs", np.log1p), ("kw_min_min", lambda v: v)):
        mong_doi = (f(kd[c]) - f(hoc[c]).mean()) / f(hoc[c]).std(ddof=0)
        assert ra[c].to_numpy() == pytest.approx(mong_doi.to_numpy(), abs=1e-9)


def test_tu_choi_cot_la(train):
    with pytest.raises(ValueError, match="chu_de"):
        tx.TienXuLySo("chuan_hoa").fit(pd.DataFrame({"num_hrefs": [1, 2, 3], "chu_de": [0, 1, 6]}))
    with pytest.raises(ValueError, match="kieu"):
        tx.TienXuLySo("yj")


# ---------- Chống rò rỉ ----------
def tham_so(bo):
    ts = pd.concat([bo.chuan_hoa_.trung_binh_, bo.chuan_hoa_.do_lech_chuan_])
    return pd.concat([ts, bo.yeo_johnson_.lambda_]) if bo.kieu == "yeo_johnson" else ts


@pytest.mark.parametrize("kieu", ["chuan_hoa", "log1p", "yeo_johnson"])
def test_sua_fold_kiem_dinh_khong_doi_tham_so(train, fold0, kieu):
    """Sửa mạnh phần kiểm định: tham số giữ nguyên từng bit. Sửa phần học: tham số phải đổi."""
    X, _ = train
    cot = ["num_hrefs", "kw_avg_avg", "LDA_00", "average_token_length"]
    X = X[cot].astype(float)
    hoc, kd = fold0
    goc = tham_so(tx.TienXuLySo(kieu).fit(X.iloc[hoc]))

    sua = X.copy()
    sua.iloc[kd] = sua.iloc[kd] * 100 + 5
    bo = tx.TienXuLySo(kieu).fit(sua.iloc[hoc])
    pd.testing.assert_series_equal(tham_so(bo), goc, check_exact=True)
    bo.transform(sua.iloc[kd])  # transform không được học lại từ phần kiểm định
    pd.testing.assert_series_equal(tham_so(bo), goc, check_exact=True)

    sua = X.copy()
    sua.iloc[hoc[:500]] = sua.iloc[hoc[:500]] * 100 + 5
    assert not (tham_so(tx.TienXuLySo(kieu).fit(sua.iloc[hoc])) == goc).any()


@pytest.mark.parametrize("kieu", ["chuan_hoa", "log1p", "yeo_johnson"])
def test_moi_dong_bien_doi_doc_lap(train, fold0, kieu):
    """Kết quả của một bài kiểm định không phụ thuộc các bài đi cùng."""
    X, _ = train
    hoc, kd = (X.iloc[v] for v in fold0)
    bo = tx.TienXuLySo(kieu).fit(hoc)
    mot = bo.transform(kd.iloc[[7]]).to_numpy()
    assert mot == pytest.approx(bo.transform(kd).iloc[[7]].to_numpy(), abs=1e-12)


# ---------- Kết quả đã lưu ----------
def test_ket_qua_da_luu_con_dung(train, tmp_path):
    for ten, bang in tx.bang_ket_qua(*train, split.doc_fold()).items():
        luu = pd.read_csv(tx.THU_MUC_KET_QUA / ten)
        lech = [c for c in bang if c.startswith("lech_")]  # cỡ sai số làm tròn, chỉ chặn trên
        assert (luu[lech] < 1e-5).all(axis=None) and (bang[lech].astype(float) < 1e-5).all(axis=None)
        data.ghi_csv(bang.drop(columns=lech), tmp_path / ten)
        pd.testing.assert_frame_equal(pd.read_csv(tmp_path / ten), luu.drop(columns=lech))


def test_lambda_bien_hai_cum_theo_ty_le_bang_0():
    """Biến gần như chỉ nhận 0 hoặc 1: lambda tối ưu xấp xỉ 1 / (p ln 2), p là tỷ lệ bằng 0."""
    X, _ = split.doc_phan()
    x = X["n_non_stop_words"]
    p = (x == 0).mean()
    assert tx.YeoJohnson().fit(x.to_frame()).lambda_.iloc[0] == pytest.approx(1 / (p * np.log(2)), rel=1e-4)
