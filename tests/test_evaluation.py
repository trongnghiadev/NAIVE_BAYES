"""Kiểm tra chỉ số: ví dụ 6 mẫu tính tay, đối chiếu scikit-learn, quy ước biên, chạy 5 fold."""

import numpy as np
import pandas as pd
import pytest
from sklearn import metrics as sk

import data
import evaluation as dg
import split

# Ví dụ 6 mẫu của nhật ký ngày 7. Nhãn đoán: 1 1 1 0 1 0 (p = 0,5 được tính là Popular).
Y6 = np.array([1, 1, 1, 1, 0, 0])
P6 = np.array([0.9, 0.68, 0.5, 0.3, 0.62, 0.1])


def log2(p):
    p = np.asarray(p, dtype=float)
    return np.log(np.column_stack([1 - p, p]))


# ---------- Tính tay ----------
@pytest.mark.parametrize("ten, gia_tri", [
    ("tp", 3), ("fp", 1), ("fn", 1), ("tn", 1),
    ("accuracy", 4 / 6), ("precision", 3 / 4), ("recall", 3 / 4),
    ("macro_f1", (3 / 4 + 1 / 2) / 2),
    ("roc_auc", 6 / 8),                       # 6 trong 8 cặp (Popular, Unpopular) xếp đúng
    ("log_loss", -np.log(0.9 * 0.68 * 0.5 * 0.3 * 0.38 * 0.9) / 6),
    ("brier", 1.2468 / 6),
    ("ece", 1.7 / 6)])                        # khoảng [0,6; 0,7) có hai mẫu: |0,65 - 0,5| * 2
def test_vi_du_6_mau(ten, gia_tri):
    assert dg.chi_so(Y6, log2(P6))[ten] == pytest.approx(gia_tri, abs=1e-14)


# ---------- Đối chiếu scikit-learn ----------
@pytest.mark.parametrize("hat_giong", range(5))
def test_khop_sklearn(hat_giong):
    g = np.random.default_rng(hat_giong)
    y = g.integers(0, 2, 500)
    p = g.beta(0.5, 0.5, 500).round(2).clip(0.001, 0.999)  # làm tròn để có nhiều điểm hòa
    m, nhan = dg.chi_so(y, log2(p)), log2(p)[:, 1] >= log2(p)[:, 0]
    ky_vong = {"accuracy": sk.accuracy_score(y, nhan), "precision": sk.precision_score(y, nhan),
               "recall": sk.recall_score(y, nhan), "macro_f1": sk.f1_score(y, nhan, average="macro"),
               "roc_auc": sk.roc_auc_score(y, p), "log_loss": sk.log_loss(y, p),
               "log_loss_chan": sk.log_loss(y, p), "brier": sk.brier_score_loss(y, p)}
    for ten, v in ky_vong.items():
        assert m[ten] == pytest.approx(v, abs=1e-12), ten


# ---------- Quy ước và trường hợp biên ----------
def test_mau_so_bang_0():
    """Không đoán bài nào Popular: Precision = 0, F1 lớp Popular = 0, không báo lỗi."""
    m = dg.chi_so([1, 1, 0], log2([0.1, 0.2, 0.3]))
    assert (m["precision"], m["recall"]) == (0, 0)
    assert m["macro_f1"] == pytest.approx((0 + 2 / 4) / 2)


def test_mot_lop():
    """Tập chấm chỉ có một lớp: AUC không xác định, chỉ số khác vẫn tính được."""
    m = dg.chi_so([1, 1], log2([0.9, 0.8]))
    assert np.isnan(m["roc_auc"]) and m["accuracy"] == 1 and m["macro_f1"] == 0.5


def test_ece_quy_uoc_bien():
    """0,1 thuộc khoảng thứ hai; 1,0 thuộc khoảng cuối, chung với 0,95."""
    assert dg.ece([1, 0], [0.1, 0.05]) == pytest.approx((0.9 + 0.05) / 2)
    assert dg.ece([1, 0], [1.0, 0.95]) == pytest.approx(0.475)


def test_log_loss_khong_chan_khac_co_chan():
    """Đoán sai với log P = -100: bản log giữ 100, bản chặn dừng ở -ln(2,2e-16) = 36,04."""
    m = dg.chi_so([0], np.array([[-100.0, 0.0]]))
    assert m["log_loss"] == 100
    assert m["log_loss_chan"] == pytest.approx(36.0437, abs=1e-4)
    assert m["log_loss_chan"] == pytest.approx(sk.log_loss([0], [1.0], labels=[0, 1]))


@pytest.mark.parametrize("y, log_p", [
    ([], np.empty((0, 2))), ([0, 2], log2([0.5, 0.5])), ([0], np.array([[np.nan, 0]])),
    ([0], np.array([[0.5, -1]])), ([0, 1], log2([0.5]))])
def test_dau_vao_sai_bao_loi(y, log_p):
    with pytest.raises(ValueError):
        dg.chi_so(y, log_p)


@pytest.mark.parametrize("lop", [dg.LopDaSo, dg.XacSuatCoDinh])
def test_baseline_mot_lop_bao_loi(lop):
    with pytest.raises(ValueError, match="hai lớp"):
        lop().fit(None, [1, 1, 1])


# ---------- Tổng hợp và quy tắc chọn ----------
def bang_gia(f1, ll):
    """{mã: 5 giá trị Macro-F1} và {mã: Log Loss} thành bảng từng fold."""
    return pd.concat([pd.DataFrame({"cau_hinh": m, "fold": range(1, 6), "macro_f1": v, "log_loss": ll[m]})
                      for m, v in f1.items()], ignore_index=True)


def test_do_lech_chuan_va_sai_so_chuan():
    """1..5: độ lệch chuẩn (chia 4) = căn 2,5; sai số chuẩn = căn 0,5."""
    b = bang_gia({"A": [1, 2, 3, 4, 5]}, {"A": 0})
    b = b.reindex(columns=["cau_hinh", "fold", *dg.CHI_SO_NHAN, *dg.CHI_SO_XAC_SUAT])
    d = dg.tong_hop(b).set_index("chi_so").loc["macro_f1"]
    assert d["do_lech_chuan"] == pytest.approx(2.5 ** 0.5)
    assert d["sai_so_chuan"] == pytest.approx(0.5 ** 0.5)


@pytest.mark.parametrize("lech_b, chon", [(0.5, "B"), (2.0, "A")])
def test_quy_tac_chon(lech_b, chon):
    """A cao nhất, s = 1,58. B kém 0,5 (dưới s) và Log Loss thấp hơn: chọn B; kém 2,0: chọn A.

    C có Log Loss thấp nhất nhưng Macro-F1 kém quá xa nên không bao giờ được chọn.
    """
    a = np.array([1, 2, 3, 4, 5.0])
    ma, b = dg.chon_cau_hinh(bang_gia({"A": a, "B": a - lech_b, "C": a - 9}, {"A": 0.9, "B": 0.7, "C": 0.1}))
    assert ma == chon and b["duoc_chon"].sum() == 1


def test_quy_tac_chon_kem_dung_bang_s():
    """Kém đúng bằng s vẫn là ứng viên ("không quá s"). Dãy -2, -2, 0, 2, 2 có phương sai 16/4 = 4
    nên s = 2, biểu diễn đúng trong máy."""
    a = np.array([-2, -2, 0, 2, 2.0])
    assert dg.chon_cau_hinh(bang_gia({"A": a, "B": a - 2}, {"A": 0.9, "B": 0.7}))[0] == "B"


# ---------- Chạy 5 fold ----------
@pytest.fixture(scope="module")
def train():
    return *split.doc_phan("train"), split.doc_fold()


class GhiLai(dg.XacSuatCoDinh):
    """Ghi lại các dòng được học và được dự đoán."""

    def fit(self, X, y):
        self.hoc = set(X.index)
        return super().fit(X, y)

    def log_xac_suat(self, X):
        self.doan = set(X.index)
        return super().log_xac_suat(X)


def test_moi_bai_duoc_doan_mot_lan_boi_mo_hinh_khong_thay_no(train):
    X, y, fold = train
    kq = dg.chay_cv(X, y, fold, GhiLai)
    assert sum(len(m.doan) for m in kq.mo_hinh) == len(X)
    assert set.union(*(m.doan for m in kq.mo_hinh)) == set(X.index)
    assert all(not m.hoc & m.doan for m in kq.mo_hinh)
    goc = split.doc_file_chia("fold.csv")
    assert (kq.du_doan["dong_csv"].to_numpy() == goc["dong_csv"]).all()
    assert (kq.du_doan["fold"] == goc["fold"] + 1).all()


def test_m0b_khop_so_tham_do(train):
    m = dg.chay_cv(*train, dg.XacSuatCoDinh).chi_so.mean()
    assert m[["log_loss", "macro_f1", "roc_auc", "brier"]].round(4).tolist() == [0.6909, 0.3479, 0.5, 0.2489]


def test_m0_chi_cham_nhan(train):
    m0, m0b = (dg.chay_cv(*train, lop).chi_so for lop in (dg.LopDaSo, dg.XacSuatCoDinh))
    assert m0[dg.CHI_SO_XAC_SUAT].isna().all(axis=None)
    pd.testing.assert_frame_equal(m0[dg.CHI_SO_NHAN], m0b[dg.CHI_SO_NHAN])


def test_cot_cam_va_lech_dong_bao_loi(train):
    X, y, fold = train
    with pytest.raises(ValueError, match="shares"):
        dg.chay_cv(X.assign(shares=1), y, fold, dg.XacSuatCoDinh)
    with pytest.raises(ValueError):
        dg.chay_cv(X, y.sort_index(), fold, dg.XacSuatCoDinh)


@pytest.mark.parametrize("phan", ["test", "t1", "t2"])
def test_script_tu_choi_phan_khac_train(phan, monkeypatch):
    monkeypatch.setattr(split, "co_tag_khoa", lambda *a: False)
    with pytest.raises(PermissionError):
        dg.doc_train_cv("", ["--phan", phan])


def test_luu_va_doc_lai(tmp_path):
    """Từ log_odds đã làm tròn trong file dựng lại được chỉ số gần như nguyên vẹn."""
    g = np.random.default_rng(0)
    X, y = pd.DataFrame({"a": g.normal(size=200)}), pd.Series(g.integers(0, 2, 200))

    class MoHinh(dg.XacSuatCoDinh):
        def log_xac_suat(self, X):
            z = 30 * X["a"].to_numpy()
            return -np.logaddexp(0, np.column_stack([z, -z]))

    fold = [(np.flatnonzero(np.arange(200) % 5 != k), np.flatnonzero(np.arange(200) % 5 == k)) for k in range(5)]
    dg.luu_ket_qua(tmp_path, {"X": dg.chay_cv(X, y, fold, MoHinh)})
    kiem_tra_file(tmp_path / "du_doan_X.csv")


def kiem_tra_file(tep):
    bang = pd.read_csv(tep.parent / "chi_so_fold.csv").set_index(["cau_hinh", "fold"])
    d = pd.read_csv(tep)
    for k, n in d.groupby("fold"):
        z = n["log_odds"].to_numpy()
        m = dg.chi_so(n["y"], -np.logaddexp(0, np.column_stack([z, -z])))
        for ten in dg.CHI_SO_NHAN + ["roc_auc", "log_loss", "brier"]:
            assert m[ten] == pytest.approx(bang.loc[(tep.stem.removeprefix("du_doan_"), k), ten], abs=2e-6), ten


@pytest.mark.parametrize("tep", sorted((data.GOC_REPO / "results").glob("*/du_doan_*.csv")), ids=lambda t: t.stem)
def test_file_du_doan_khop_bang_chi_so(tep):
    """Mọi file dự đoán trong results/ phải khớp bảng chỉ số nằm cạnh nó."""
    # M0 chỉ có nhãn; du_doan_nested đối chiếu với nested_fold.csv trong test_run_nested_cv.py
    # kiem_thu_cai_tien_thoi_gian chia theo cửa sổ, đối chiếu trong test_final_improvement_time.py
    if tep.stem not in ("du_doan_M0", "du_doan_nested") and tep.parent.name != "kiem_thu_cai_tien_thoi_gian":
        kiem_tra_file(tep)
