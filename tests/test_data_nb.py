"""Kiểm tra các bản Naive Bayes dùng thêm thông tin từ dữ liệu (report/28)."""

import numpy as np
import pandas as pd
import pytest

import data_nb as dn
import research_nb as rn
import run_research_data as rd
import split


@pytest.fixture(scope="module")
def dl():
    X, y = split.doc_phan("train")
    m = split.doc_mo_ta_train()
    rd.DL.update(shares=m["shares"], url=split.doc_url_train())
    return X.iloc[:2500], y.iloc[:2500], m["timedelta"].iloc[:2500], m["shares"]


def test_nhan_rat_cung_va_khong_bo_bai_nao_la_khoi_goc(dl):
    X, y, _, sh = dl
    s, goc = np.ones(len(y)), rn.DonBien().fit(X, y.to_numpy(), np.ones(len(y))).transform(X[:50])
    np.testing.assert_allclose(dn.NhanKhac(rn.DonBien, sh, "bo", 0.0).fit(X, y.to_numpy(), s).transform(X[:50]), goc)
    lech = sh.where(sh != dn.NGUONG, dn.NGUONG + 1)  # bài đúng ngưỡng là Popular
    np.testing.assert_allclose(dn.NhanKhac(rn.DonBien, lech, "mem", 1e-5).fit(X, y.to_numpy(), s).transform(X[:50]), goc, atol=1e-9)


def test_mot_lop_con_la_naive_bayes_co_T(dl):
    X, y, n, sh = dl
    a = dn.NBLopCon(sh, 1).fit(X, y, n)
    b = rn.MoHinh([rn.DonBien], "nhiet_do").fit(X, y, n)
    z, w = a.log_odds(X[:80]), b.log_odds(X[:80])
    np.testing.assert_allclose(z - z.mean(), w - w.mean(), atol=5e-3)


def test_lop_con_chia_deu_va_khong_lan_lop(dl):
    X, y, _, sh = dl
    d = dn.DiemLopCon(sh, 3).fit(X, y.to_numpy())
    p = np.exp(d.tn_)
    assert p[3:].sum() == pytest.approx(y.mean(), abs=0.01) and p.min() > 0.08


def test_kenh_cha_kappa_lon_la_naive_bayes_tren_bien_con_lai(dl):
    X, y, _, _ = dl
    s = np.ones(len(y))
    a = dn.KenhCha(10, 1e12).fit(X, y.to_numpy(), s).transform(X[:60])[:, 1:]
    Z = dn.KenhCha._con(X)
    np.testing.assert_allclose(a, rn.DonBien().fit(Z, y.to_numpy(), s).transform(Z[:60]), atol=1e-6)


def test_bien_tu_url():
    u = pd.Series(["http://mashable.com/2013/11/24/how-you-7-things/", "http://mashable.com/2014/01/02/cat-video/"])
    np.testing.assert_array_equal(dn.bien_lich(u), [[11, 24], [1, 2]])
    np.testing.assert_array_equal(dn.bien_tieu_de(u).iloc[:, :4], [[1, 1, 1, 0], [0, 0, 0, 1]])


@pytest.mark.parametrize("ma", ["N_MEM5", "N_LOP3", "N_KENH_MEM5", "S8_LOP3"])
def test_du_doan_khong_dung_shares_cua_bai_duoc_cham(dl, ma):
    """Làm hỏng shares của các bài chấm: dự đoán phải giữ nguyên."""
    X, y, n, sh = dl
    X = rd.bo_bien(X, n, rd.CAU_HINH[ma][2])
    ra = []
    for hong in (False, True):
        g = sh.copy()
        if hong:
            g.loc[X.index[2000:]] = 10**6
        rd.DL["shares"] = g
        ra.append(rd.CAU_HINH[ma][1]().fit(X[:2000], y[:2000], n[:2000]).log_odds(X[2000:2100]))
    rd.DL["shares"] = sh
    np.testing.assert_array_equal(*ra)


def test_chon_tung_buoc_bo_cot_trung_va_cot_nhieu():
    """Hai bản sao của cùng bằng chứng và hai cột nhiễu: chỉ giữ một bản sao và cột có ích còn lại."""
    g = np.random.default_rng(0)
    y = g.integers(0, 2, 20_000)
    a, b = (g.normal(size=20_000) + (2 * y - 1) * m for m in (1.0, 0.8))
    F = np.column_stack([a, a, g.normal(size=(20_000, 2)), b])
    c = dn.chon_tung_buoc(F, y)
    assert len(c) == 2 and 4 in c and ({0, 1} & set(c))


def test_nb_chon_bien_bang_naive_bayes_tren_tap_da_chon(dl):
    X, y, n, _ = dl
    m = dn.NBChonBien(rn.DonBien).fit(X, y, n)
    Z = X.iloc[:, np.sort(m.chon_)]
    k = rn.MoHinh([rn.DonBien], "nhiet_do").fit(Z, y, n)
    assert 2 <= len(m.chon_) < 58
    np.testing.assert_allclose(m.log_odds(X[:60]), k.log_odds(Z[:60]), atol=1e-6)


@pytest.mark.filterwarnings("error")
def test_chon_tung_buoc_khong_tran_so_khi_diem_lon():
    """Nhân mọi cột với 100 không đổi tập được chọn."""
    g = np.random.default_rng(1)
    y = g.integers(0, 2, 5000)
    F = g.normal(size=(5000, 6)) + np.outer(2 * y - 1, [0.6, 0.5, 0.3, 0.1, 0, 0])
    np.testing.assert_array_equal(dn.chon_tung_buoc(F, y), dn.chon_tung_buoc(100 * F, y))


def test_bien_ghep_khop_bang_hai_chieu():
    """XOR: hai biến riêng vô dụng, biến ghép cho đúng log tỷ số của bảng hai chiều và được chọn đầu tiên."""
    g = np.random.default_rng(2)
    a, b, e = (g.integers(0, 2, 6000) for _ in range(3))
    y = np.where(g.random(6000) < 0.9, a ^ b, 1 - (a ^ b))
    X = pd.DataFrame({"is_weekend": a, "weekday_is_monday": b, "weekday_is_sunday": e})
    s = np.ones(6000)
    k = dn.BienGhep(1).fit(X, y, s)
    dem = np.array([[[((a == i) & (b == j) & (y == c)).sum() for j in (0, 1)] for i in (0, 1)] for c in (0, 1)])
    dung = np.log(dem[1] / (y == 1).sum()) - np.log(dem[0] / (y == 0).sum())
    np.testing.assert_allclose(k.transform(X)[:, 0], dung[a, b], atol=0.03)
    F = dn.Kho(rn.DonBien, lambda: dn.BienGhep(1)).fit(X, y, s).transform(X)
    assert F.shape[1] == 4 and dn.chon_tung_buoc(F, y)[0] == 3


def test_cap_trung_lap_tim_ra_ban_sao(dl):
    X, y, _, _ = dl
    Z = X[["kw_avg_avg", "num_imgs", "LDA_00"]].assign(kw_max_avg=X["kw_avg_avg"])
    c = rn.CapBien(1, 5, True).fit(Z, y.to_numpy(), np.ones(len(y)))
    assert set(c.cap_[0]) == {0, 3}


def test_cot_ghep_la_cung_mot_cap_o_moi_fold_trong(dl, monkeypatch):
    """Lỗi từng có: mỗi fold trong tự chọn cặp nên cột thứ q trộn nhiều cặp khác nhau."""
    X, y, n, _ = dl
    thay, goc = [], dn.CapBien.fit
    monkeypatch.setattr(dn.CapBien, "fit", lambda k, *a: (goc(k, *a), thay.append(list(k.cap_)))[0])
    dn.NBChonBien(lambda: dn.Kho(rn.DonBien, lambda: dn.BienGhep(15))).fit(X, y, n)
    assert len(thay) >= 4 and all(c == thay[0] for c in thay)
    thay.clear()
    rn.MoHinh([rn.DonBien, lambda: rn.CapBien(15)], co_dinh_cap=True).fit(X, y, n)
    assert len(thay) >= 4 and all(c == thay[0] for c in thay)
    thay.clear()
    rn.MoHinh([rn.DonBien, lambda: rn.CapBien(15)]).fit(X, y, n)
    assert any(c != thay[0] for c in thay)  # mặc định vẫn là cách chạy cũ của report/27


def test_phan_hoach_moi_bien_chi_dung_mot_lan_va_thay_duoc(dl):
    X, y, n, _ = dl
    m = dn.NBChonBien(lambda: dn.Kho(rn.DonBien, lambda: dn.BienGhep(20)), True).fit(X, y, n)
    dung = [b for c in m.chon_ for b in m.bien_[c]]
    assert len(dung) == len(set(dung)) and len(m.chon_) > 2
    g = np.random.default_rng(0)
    v = g.integers(0, 2, 8000)
    a, b = (g.normal(size=8000) + 1.0 * (2 * v - 1) for _ in range(2))
    F = np.column_stack([1.5 * a, b * 0.3, a + b])  # cột 2 là bản ghép đủ thông tin của biến A và B
    assert list(dn.chon_phan_hoach(F, v, [{"A"}, {"B"}, {"A", "B"}])) == [2]


def test_tan_suat_voi_toan_bo_mau_la_chon_mot_lan(dl):
    """Mỗi mẫu con là toàn bộ dữ liệu thì mọi lần chọn giống nhau, mô hình trùng với chọn biến một lần."""
    X, y, n, _ = dl
    a = dn.NBChonBien(rn.DonBien).fit(X, y, n).log_odds(X)
    np.testing.assert_allclose(dn.NBTanSuat(rn.DonBien, 2, 1.0).fit(X, y, n).log_odds(X), a, rtol=1e-4, atol=1e-5)
    m = dn.NBTanSuat(rn.DonBien, 4, 0.5).fit(X, y, n)
    assert m.w_.min() >= 0 and m.w_.max() <= 1 + 1e-9 and len(np.unique(m.w_.round(6))) > 2
