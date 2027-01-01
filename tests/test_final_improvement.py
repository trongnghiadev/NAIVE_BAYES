"""Chấm một lần các phương án cải tiến: khóa, che nhãn và shares của bài test."""

import json

import numpy as np
import pandas as pd
import pytest

import run_final_improvement as fi


def test_chua_khoa_thi_khong_doc_test(monkeypatch):
    monkeypatch.setattr(fi, "co_tag_khoa", lambda **k: False)
    monkeypatch.setattr(fi, "doc_phan", lambda *a, **k: pytest.fail("đã đọc dữ liệu"))
    with pytest.raises(SystemExit, match="chưa khóa"):
        fi.cham()


def test_ma_nguon_doi_sau_khi_khoa_thi_dung(monkeypatch, tmp_path):
    (tmp_path / "k.json").write_text(json.dumps({"sha256": {"data_nb.py": "sai"}}), encoding="utf-8")
    monkeypatch.setattr(fi, "co_tag_khoa", lambda **k: True)
    monkeypatch.setattr(fi, "KHOA", tmp_path / "k.json")
    monkeypatch.setattr(fi, "RA", tmp_path)
    monkeypatch.setattr(fi, "doc_phan", lambda *a, **k: pytest.fail("đã đọc dữ liệu"))
    with pytest.raises(SystemExit, match="mã đã đổi"):
        fi.cham()


def test_mo_hinh_khong_thay_nhan_va_shares_cua_bai_cham(monkeypatch, tmp_path):
    n, thay = 10, {}
    X = pd.DataFrame({"a": np.arange(n, dtype=float)}, index=np.arange(n) + 50)
    y, s = pd.Series(1, index=X.index), pd.Series(3000, index=X.index)

    def chay(ds, X, y, ngay, lan, tm):
        thay.update(y=y.copy(), s=fi.rd.DL["shares"].copy())

    monkeypatch.setattr(fi.rd, "DL", {})
    monkeypatch.setattr(fi.rd, "chay", chay)
    monkeypatch.setattr(fi.rd, "doc", lambda m, tm: pd.DataFrame({"dong_csv": X.index[7:], "z": 1.0}))
    d = fi.du_doan(["C0"], X, y, s * 1.0, s, s, np.arange(7), np.arange(7, n), tmp_path)
    assert (thay["y"].iloc[7:] == 0).all() and thay["s"].iloc[7:].isna().all() and thay["s"].iloc[:7].eq(3000).all()
    assert list(d["y"]) == [1, 1, 1] and s.eq(3000).all() and y.eq(1).all()


def test_url_cua_test_bi_khoa_nhu_du_lieu():
    import split
    with pytest.raises(PermissionError):
        split.doc_url("test")
    assert split.doc_url("train").index.equals(split.doc_phan("train")[0].index)
