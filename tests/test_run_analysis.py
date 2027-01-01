"""Kiểm tra phần phân tích sau khi chấm, trên kết quả chạy khô thu gọn (chỉ bài train)."""

import json

import numpy as np
import pandas as pd
import pytest

import run_analysis as ra
import run_final as rf
import split

pytestmark = pytest.mark.filterwarnings("ignore:invalid value encountered:RuntimeWarning")


@pytest.fixture(scope="module")
def ch():
    c = json.loads((rf.THU_MUC_KHO / "khoa_nhap.json").read_text(encoding="utf-8"))
    c["mo_hinh"]["M13"]["so_cay"] = 10
    c["kiem_dinh"] |= {"so_hoan_vi": 99, "so_bootstrap": 20}
    return c


@pytest.fixture(scope="module")
def goc(ch, tmp_path_factory):
    X, y = split.doc_phan("train")
    nguon = rf.NguonKho(X.iloc[:3000], y.iloc[:3000], split.doc_mo_ta("train").iloc[:3000], (np.arange(2000), np.arange(2000, 3000)))
    t = tmp_path_factory.mktemp("kho")
    rf.chay_kho(ch, nguon, t, giu_du_doan=True)
    return t


@pytest.fixture(scope="module")
def cham(goc):
    return ra.doc_cham(goc, "_gia")


def test_du_bang_va_hinh(ch, cham):
    bang, hinh = ra.phan_tich(ch, cham)
    b = bang["ket_qua_chinh.csv"].set_index("mo_hinh")
    assert list(b.index) == list(ch["mo_hinh"])
    assert b.drop(index="M0").notna().all().all()  # M0 chỉ có chỉ số nhãn
    assert set(hinh) == {"ma_tran_nham_lan", "roc_precision_recall", "reliability", "sau_cap", "loi_theo_nhom", "t1_theo_cua_so"}
    d = bang["do_ben.csv"].set_index("mo_hinh")
    assert list(d.index) == [*ra.HANG_DO_BEN, "M9"] and d["macro_f1_a2"].notna().all()
    assert d.loc["M6", "hang_cv"] == d.loc["M10", "hang_cv"] == 2  # cùng nhãn nên cùng hạng
    assert (bang["reliability.csv"].groupby("cau_hinh")["so_bai"].sum() == 1000).all()
    for h in hinh.values():
        ra.plt.close(h)


def test_cv_khop_bang_da_luu(ch):
    """Cột CV lấy đúng dòng: so với các bảng tổng hợp đã lưu."""
    b = ra.bang_cv(ch)
    tong = pd.read_csv(ra.KET_QUA / "doi_chung" / "bang_so_sanh.csv").set_index("cau_hinh")
    for ma, ten in (("M1", "M1"), ("M5", "M5_10"), ("M6", "M6_3"), ("M6_10", "M6_10"), ("M12", "M12")):
        assert b.loc[ma, "macro_f1"] == pytest.approx(tong.loc[ten, "macro_f1"], abs=2e-6)
        assert b.loc[ma, "log_loss"] == pytest.approx(tong.loc[ten, "log_loss"], abs=2e-6)
    assert b.loc["M8", "log_loss"] == pytest.approx(0.640841, abs=2e-6)
    assert b.loc["M9", "macro_f1"] > b.loc["M9_05", "macro_f1"]


def test_thu_hang_doi(ch, cham):
    """Đặt Macro-F1 ở T1, T2 bằng CV thì hạng giữ nguyên ở hai cột đó; đảo M12 xuống cuối T1 thì hạng đổi."""
    cv = ra.bang_cv(ch)["macro_f1"]
    gia = {p: {"chi_so.csv": pd.DataFrame({"mo_hinh": cv.index, "macro_f1": cv.to_numpy()})} for p in ("t1", "t2")}
    b = ra.bang_do_ben(ch, gia).set_index("mo_hinh").loc[ra.HANG_DO_BEN]
    assert (b["hang_cv"] == b["hang_t1"]).all() and (b["hang_cv"] == b["hang_t2"]).all()
    gia["t1"]["chi_so.csv"].loc[cv.index == "M12", "macro_f1"] = 0
    b = ra.bang_do_ben(ch, gia).set_index("mo_hinh")
    assert b.loc["M12", "hang_t1"] == 6 and b.loc["M12", "thu_hang_thay_doi"] == "có"


def test_tu_choi_khi_chua_du_hoac_bi_sua(goc, tmp_path):
    with pytest.raises(SystemExit, match="chưa chấm xong"):
        ra.doc_cham(tmp_path)
    f = goc / "t2_gia" / "du_doan.csv"
    noi_dung = f.read_bytes()
    try:
        f.write_bytes(noi_dung + b" ")
        with pytest.raises(SystemExit, match="SHA-256"):
            ra.doc_cham(goc, "_gia")
    finally:
        f.write_bytes(noi_dung)
