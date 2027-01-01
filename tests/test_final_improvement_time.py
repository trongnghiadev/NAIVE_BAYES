"""Chấm cải tiến theo thời gian: khóa, mỗi cửa sổ chỉ thấy bài của nó, tiêu chí chính."""

import numpy as np
import pandas as pd
import pytest

import run_final_improvement_time as ft


def test_thieu_mot_trong_hai_tag_thi_dung(monkeypatch):
    monkeypatch.setattr(ft, "doc_phan", lambda *a, **k: pytest.fail("đã đọc dữ liệu"))
    for co in (ft.TAG, ft.fi.TAG):
        monkeypatch.setattr(ft, "co_tag_khoa", lambda ten: ten == co)
        with pytest.raises(SystemExit, match="cần tag"):
            ft.cham()


def _du_lieu():
    i = pd.RangeIndex(100, 109)
    return pd.DataFrame({"a": np.arange(9.0)}, i), pd.Series([0, 1, 0] * 3, i), pd.DataFrame({"timedelta": np.arange(9, 0, -1), "shares": 1}, i), pd.Series("u", i)


def _cua_so(X, y, mt, h, k):
    return X.loc[h], y.loc[h], X.loc[k], y.loc[k], mt.loc[k]


def test_moi_cua_so_khong_thay_bai_ve_sau(monkeypatch, tmp_path):
    X, y, mt, url = _du_lieu()
    thay = []

    def gia(ds, Xc, yc, ngay, shares, u, hoc, cham, tm):
        thay.append((list(Xc.index[hoc]), list(Xc.index[cham])))
        return pd.DataFrame({"dong_csv": Xc.index[cham], "y": yc.iloc[cham].to_numpy(), "z_C0": 0.0})

    class M:
        fit = lambda s, X, y: s
        log_odds = lambda s, X: np.zeros(len(X))

    monkeypatch.setattr(ft.fi, "du_doan", gia)
    monkeypatch.setattr(ft, "MoHinhKhoa", lambda c: M())
    i = X.index
    d = ft.du_doan("t1", [_cua_so(X, y, mt, i[:3], i[3:6]), _cua_so(X, y, mt, i[:6], i[6:])], ["C0"], X, y, mt, url, {"mo_hinh": {"M13": {}}}, tmp_path)
    assert thay == [(list(i[:3]), list(i[3:6])), (list(i[:6]), list(i[6:]))] and list(d["cua_so"]) == [1] * 3 + [2] * 3
    with pytest.raises(AssertionError, match="cũ hơn"):
        ft.du_doan("t1", [_cua_so(X, y, mt, i[3:6], i[:3])], ["C0"], X, y, mt, url, {"mo_hinh": {"M13": {}}}, tmp_path)


def test_tieu_chi_chinh():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 3000)
    d = pd.DataFrame({"y": y, "timedelta": np.arange(3000) // 30, "z_A": 0.0, "z_TOT": (2 * y - 1) * 0.5, "z_XAU": (1 - 2 * y) * 0.5})
    h = pd.DataFrame(ft.danh_gia("x", d, ["TOT", "XAU"], ["A"], {})[1]).query("chi_so == 'log_loss'").set_index("b")
    assert h.loc["TOT", "dat"] and not h.loc["XAU", "dat"] and h.loc["TOT", "hieu"] < 0 < h.loc["XAU", "hieu"]
    assert h.loc["TOT", "chinh_duoi"] <= h.loc["TOT", "ktc_duoi"] and h.loc["TOT", "chinh_tren"] >= h.loc["TOT", "ktc_tren"]
