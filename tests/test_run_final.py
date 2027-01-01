"""Kiểm tra khóa và chương trình chấm. Mọi kiểm tra dùng repo giả trong thư mục tạm và bài TRAIN; không bao giờ
gọi chay_that với nguồn thật, kể cả sau khi repo đã có tag."""

import json
import shutil

import numpy as np
import pandas as pd
import pytest

import khoa
import locked_config as lc
import run_final as rf
import split
from calibration import MoHinhHieuChinh, log_p_tu_log_odds
from categorical_nb import QuyTrinhPhanLoai
from evaluation import chi_so

MA_COMMIT = "a" * 40
pytestmark = pytest.mark.filterwarnings("ignore:invalid value encountered:RuntimeWarning")


@pytest.fixture(scope="module")
def nhap():
    return json.loads((rf.THU_MUC_KHO / "khoa_nhap.json").read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def nguon():
    """2.500 bài train đầu tiên; 500 bài cuối làm test giả."""
    X, y = split.doc_phan("train")
    return rf.NguonKho(X.iloc[:2500], y.iloc[:2500], split.doc_mo_ta("train").iloc[:2500], (np.arange(2000), np.arange(2000, 2500)))


@pytest.fixture(scope="module")
def nho(nhap):
    """Cấu hình thật của bản nháp, thu gọn để chạy nhanh: ít mô hình, ít cây, ít lần lấy mẫu."""
    ch = json.loads(json.dumps(nhap))
    ch["mo_hinh"]["M13"]["so_cay"] = 10
    ch["kiem_dinh"] |= {"so_hoan_vi": 199, "so_bootstrap": 50}
    for p in ("t1", "t2"):
        ch[p]["mo_hinh"], ch[p]["hoc_lai_T"] = ["M1", "M6", "M9"], ["M9"]
    return ch | {"ban_nhap": False}


@pytest.fixture
def repo(tmp_path, nho):
    """Repo giả đã khóa đủ: src/, configs/, bản kê và tag."""
    for t in ("src", "configs"):
        shutil.copytree(split.GOC_REPO / t, tmp_path / t, ignore=shutil.ignore_patterns("__pycache__", "khoa*.json"))
    for t in lc.FILE_MOI_TRUONG:
        shutil.copy(split.GOC_REPO / t, tmp_path / t)
    khoa.ghi_json(nho, tmp_path / "configs" / lc.TEN_KHOA)
    khoa.ghi_json({"sha256": lc.tinh_manifest(tmp_path)}, tmp_path / "configs" / lc.TEN_MANIFEST)
    (tmp_path / ".git" / "refs" / "tags").mkdir(parents=True)
    (tmp_path / ".git" / "refs" / "tags" / split.TAG_KHOA).write_text(MA_COMMIT + "\n")
    return tmp_path


# ---------- Khóa ----------
def test_du_dieu_kien_thi_doc_duoc(repo, nho):
    assert lc.doc_cau_hinh_khoa(repo) == nho


def test_chua_co_tag(repo, nguon):
    (repo / ".git" / "refs" / "tags" / split.TAG_KHOA).unlink()
    with pytest.raises(PermissionError, match="chưa có tag"):
        rf.chay_that("test", goc=repo, nguon=nguon)
    assert not (repo / "results").exists()


@pytest.mark.parametrize("pha, thong_bao", [
    (lambda r: (r / "src" / "threshold.py").open("a").write("\n# x"), "src/threshold.py: đã sửa"),
    (lambda r: (r / "src" / "moi.py").write_text("x = 1"), "src/moi.py: mới thêm"),
    (lambda r: (r / "src" / "eda.py").unlink(), "src/eda.py: đã xóa"),
    (lambda r: (r / "configs" / "khoa.json").write_text("{}"), "configs/khoa.json: đã sửa"),
    (lambda r: (r / "requirements.txt").open("a").write("x==1\n"), "requirements.txt: đã sửa"),
    (lambda r: (r / "configs" / "khoa_manifest.json").unlink(), "Thiếu")])
def test_khac_ban_khoa_thi_tu_choi(repo, nguon, pha, thong_bao):
    pha(repo)
    with pytest.raises(PermissionError, match=thong_bao):
        rf.chay_that("test", goc=repo, nguon=nguon)


def test_doi_ky_tu_xuong_dong_khong_bi_coi_la_sua(repo):
    f = repo / "src" / "threshold.py"
    f.write_bytes(f.read_bytes().replace(b"\r\n", b"\n").replace(b"\n", b"\r\n"))
    assert lc.khac_manifest(repo) == []


def test_ban_nhap_bi_tu_choi(repo, nho):
    khoa.ghi_json(nho | {"ban_nhap": True}, repo / "configs" / lc.TEN_KHOA)
    khoa.ghi_json({"sha256": lc.tinh_manifest(repo)}, repo / "configs" / lc.TEN_MANIFEST)
    with pytest.raises(PermissionError, match="bản nháp"):
        lc.doc_cau_hinh_khoa(repo)


def test_khoa_that_khong_ghi_de(repo):
    with pytest.raises(SystemExit, match="đã có tag"):
        khoa.kiem_tra_truoc_khi_khoa(repo)
    (repo / ".git" / "refs" / "tags" / split.TAG_KHOA).unlink()
    with pytest.raises(SystemExit, match="không ghi đè"):
        khoa.kiem_tra_truoc_khi_khoa(repo)


# ---------- Trình tự, chấm một lần, lỗi giữa chừng ----------
def test_chay_du_ba_phan(repo, nguon):
    kq = repo / "results" / "kiem_thu"
    for sai in ("t1", "t2"):
        with pytest.raises(PermissionError, match="Sai thứ tự"):
            rf.chay_that(sai, goc=repo, nguon=nguon)
    ra = {p: rf.chay_that(p, goc=repo, nguon=nguon) for p in rf.THU_TU}
    for p in rf.THU_TU:
        with pytest.raises(PermissionError, match="đúng một lần"):
            rf.chay_that(p, goc=repo, nguon=nguon)
    su_kien = [json.loads(d)["su_kien"] for d in (kq / "nhat_ky_chay.jsonl").read_text(encoding="utf-8").splitlines()]
    assert su_kien == ["bat_dau", "da_ghi_du_doan", "xong"] * 3

    d = pd.read_csv(kq / "test" / "du_doan.csv")
    assert len(d) == 500 and list(d["dong_csv"]) == list(nguon.X.index[2000:])
    b = ra["test"]["chi_so.csv"].set_index("mo_hinh")
    assert set(b.index) == set(khoa.CAP_KIEM_DINH[0][:2]) | set(json.loads((repo / "configs/khoa.json").read_text(encoding="utf-8"))["mo_hinh"])
    assert np.isnan(b.loc["M0", "log_loss"]) and not np.isnan(b.loc["M0", "macro_f1"])
    mong_doi = chi_so(d["y"], log_p_tu_log_odds(d["z_M6"]))
    assert b.loc["M6", "macro_f1"] == mong_doi["macro_f1"] and b.loc["M6", "log_loss"] == mong_doi["log_loss"]
    k = ra["test"]["kiem_dinh.csv"]
    assert [tuple(r) for r in k[["a", "b", "chi_so"]].to_numpy()] == khoa.CAP_KIEM_DINH
    np.testing.assert_allclose(k["gia_tri_b"] - k["gia_tri_a"], k["hieu_b_tru_a"], atol=1e-12)
    assert ra["t1"]["chi_so_cua_so.csv"]["cua_so"].nunique() == 5
    assert "M9_hoc_lai_T" in set(ra["t2"]["chi_so.csv"]["mo_hinh"])


def test_loi_truoc_khi_ghi_du_doan(repo, nguon, monkeypatch):
    """Lỗi khi học: có dấu vết, không có file; chạy lại phải nêu lý do."""
    with monkeypatch.context() as m:
        m.setattr(rf, "du_doan", lambda *_: (_ for _ in ()).throw(MemoryError("hết bộ nhớ")))
        with pytest.raises(MemoryError):
            rf.chay_that("test", goc=repo, nguon=nguon)
    nk = rf.NhatKy(repo / "results" / "kiem_thu" / "nhat_ky_chay.jsonl")
    assert [d["su_kien"] for d in nk.doc("test")] == ["bat_dau", "loi"] and nk.doc("test")[0]["tag"] == MA_COMMIT
    with pytest.raises(PermissionError, match="--chay-lai"):
        rf.chay_that("test", goc=repo, nguon=nguon)
    rf.chay_that("test", ly_do="hết bộ nhớ ở lần 1", goc=repo, nguon=nguon)
    assert nk.doc("test")[2]["ly_do_chay_lai"] == "hết bộ nhớ ở lần 1" and nk.co("test", "xong")


def test_loi_sau_khi_ghi_du_doan(repo, nguon, monkeypatch):
    """Lỗi khi tính chỉ số: lần sau dùng lại đúng file dự đoán, không học lại; file bị sửa thì từ chối."""
    with monkeypatch.context() as m:
        m.setattr(rf, "danh_gia", lambda *_: 1 / 0)
        with pytest.raises(ZeroDivisionError):
            rf.chay_that("test", goc=repo, nguon=nguon)
    f = repo / "results" / "kiem_thu" / "test" / "du_doan.csv"
    noi_dung = f.read_bytes()
    monkeypatch.setattr(rf, "du_doan", lambda *_: pytest.fail("không được học lại"))
    f.write_bytes(noi_dung + b" ")
    with pytest.raises(PermissionError, match="SHA-256"):
        rf.chay_that("test", goc=repo, nguon=nguon)
    f.write_bytes(noi_dung)
    rf.chay_that("test", goc=repo, nguon=nguon)
    assert f.read_bytes() == noi_dung


def nhat_ky(repo):
    return rf.NhatKy(repo / "results" / "kiem_thu" / "nhat_ky_chay.jsonl")


def chay_den_khi_ghi_du_doan(repo, nguon, monkeypatch):
    """Chạy test giả rồi dựng lại trạng thái máy tắt ngay sau os.replace: có file, nhật ký chỉ có bat_dau."""
    with monkeypatch.context() as m:
        m.setattr(rf, "danh_gia", lambda *_: 1 / 0)
        with pytest.raises(ZeroDivisionError):
            rf.chay_that("test", goc=repo, nguon=nguon)
    nk = nhat_ky(repo)
    dong = nk.duong_dan.read_bytes().splitlines(keepends=True)
    return nk, dong


def test_may_tat_giua_doi_ten_va_ghi_nhat_ky(repo, nguon, monkeypatch):
    nk, dong = chay_den_khi_ghi_du_doan(repo, nguon, monkeypatch)
    nk.duong_dan.write_bytes(dong[0])
    monkeypatch.setattr(rf, "du_doan", lambda *_: pytest.fail("không được học lại"))
    rf.chay_that("test", goc=repo, nguon=nguon)
    assert [d["su_kien"] for d in nk.doc("test")] == ["bat_dau", "da_ghi_du_doan", "danh_gia_tu_file_co_san", "xong"]
    assert "bo_sung" in nk.doc("test")[1]


@pytest.mark.parametrize("giu", [[], [0, 2]])  # không có dòng nào; hoặc bat_dau rồi loi
def test_file_du_doan_khong_ro_nguon_bi_tu_choi(repo, nguon, monkeypatch, giu):
    nk, dong = chay_den_khi_ghi_du_doan(repo, nguon, monkeypatch)
    nk.duong_dan.write_bytes(b"".join(dong[i] for i in giu))
    with pytest.raises(PermissionError, match="không ghi lần chạy nào"):
        rf.chay_that("test", goc=repo, nguon=nguon)


def test_dong_cuoi_cut_duoc_bo_qua_va_bao(repo, nguon, monkeypatch):
    """Cắt giữa dòng da_ghi_du_doan: còn bat_dau và file dự đoán, nên đánh giá tiếp được."""
    nk, dong = chay_den_khi_ghi_du_doan(repo, nguon, monkeypatch)
    cut = dong[1][:25]
    nk.duong_dan.write_bytes(dong[0] + cut)
    rf.chay_that("test", goc=repo, nguon=nguon)
    assert nk.doc("nhat_ky")[0]["su_kien"] == "dong_cut" and nk.co("test", "xong")
    assert cut in nk.duong_dan.read_bytes()  # dòng cụt vẫn còn nguyên trong nhật ký
    with pytest.raises(PermissionError, match="đúng một lần"):
        rf.chay_that("test", goc=repo, nguon=nguon)


def test_dong_cuoi_du_nhung_thieu_xuong_dong(tmp_path):
    nk = rf.NhatKy(tmp_path / "n.jsonl")
    nk.ghi("test", "bat_dau")
    nk.duong_dan.write_bytes(nk.duong_dan.read_bytes().rstrip(b"\n"))
    nk.xu_ly_dong_cut()
    nk.ghi("test", "loi")
    assert [d["su_kien"] for d in nk.doc("test")] == ["bat_dau", "loi"] and nk.doc("nhat_ky") == []


@pytest.mark.parametrize("sau", [b'{"phan": "test", "su_kien": "xong"}\n',
                                 b'{"phan": "nhat_ky", "su_kien": "dong_cut", "sha256_dong": "sai"}\n'])
def test_dong_giua_hong_thi_dung(tmp_path, sau):
    nk = rf.NhatKy(tmp_path / "n.jsonl")
    nk.duong_dan.write_bytes(b'{"phan": "te\n' + sau)
    nk.xu_ly_dong_cut()
    with pytest.raises(ValueError, match="dòng 1 hỏng"):
        nk.doc("test")


# ---------- Sửa lỗi mã sau khi khóa ----------
def sua_ma(repo):
    with (repo / "src" / "threshold.py").open("a", encoding="utf-8") as f:
        f.write("\n# sửa lỗi\n")


def test_ban_ke_bo_sung(repo, nho):
    sua_ma(repo)
    assert khoa.lap_ban_ke_bo_sung("sai tên cột", repo) == ["src/threshold.py: đã sửa"]
    with pytest.raises(PermissionError, match="khoa-cau-hinh-2"):
        lc.doc_cau_hinh_khoa(repo)  # chưa có tag thứ hai
    (repo / ".git" / "refs" / "tags" / lc.TAG_BO_SUNG).write_text("b" * 40)
    assert lc.doc_cau_hinh_khoa(repo) == nho
    sua_ma(repo)  # sửa thêm sau bản kê thứ hai
    with pytest.raises(PermissionError, match="đã sửa"):
        lc.doc_cau_hinh_khoa(repo)
    with pytest.raises(SystemExit, match="không ghi đè"):
        khoa.lap_ban_ke_bo_sung("lần nữa", repo)


def test_ban_ke_bo_sung_khong_cho_doi_cau_hinh(repo, nho):
    khoa.ghi_json(nho | {"seed": 1}, repo / "configs" / lc.TEN_KHOA)
    with pytest.raises(SystemExit, match="không được đổi cấu hình"):
        khoa.lap_ban_ke_bo_sung("đổi seed", repo)
    # Ghi tay bản kê khớp với cấu hình đã đổi cũng bị từ chối
    khoa.ghi_json({"ly_do": "x", "sha256_manifest_goc": lc.sha256_van_ban(repo / "configs" / lc.TEN_MANIFEST),
                   "sha256": lc.tinh_manifest(repo)}, repo / "configs" / lc.TEN_BO_SUNG)
    (repo / ".git" / "refs" / "tags" / lc.TAG_BO_SUNG).write_text("b" * 40)
    with pytest.raises(PermissionError, match="không được đổi configs"):
        lc.doc_cau_hinh_khoa(repo)


def test_ban_ke_bo_sung_can_ly_do_va_file_da_sua(repo):
    with pytest.raises(SystemExit, match="lý do"):
        khoa.lap_ban_ke_bo_sung("không sửa gì", repo)
    sua_ma(repo)
    with pytest.raises(SystemExit, match="lý do"):
        khoa.lap_ban_ke_bo_sung(" ", repo)


def test_thu_muc_kho_khong_duoc_nam_trong_results():
    with pytest.raises(SystemExit, match="ngoài results"):
        rf.main(["--chay-kho", "--thu-muc", str(rf.THU_MUC_THAT)])


def test_main_doi_chon_phan():
    with pytest.raises(SystemExit, match="Chọn phần"):
        rf.main([])


def test_nguon_that_khong_co_quyen_bi_chan(nho, monkeypatch, tmp_path):
    monkeypatch.setattr(split, "GOC_REPO", tmp_path)  # repo không có tag
    for phan in rf.THU_TU:
        with pytest.raises(PermissionError):
            rf.NguonThat(True).cua_so(phan, nho)


# ---------- Khối thời gian ----------
def test_chia_khoi_khong_tach_ngay_va_gan_bang_nhau():
    g = np.random.default_rng(0)
    td = g.integers(133, 732, 31_692)
    k = rf.chia_khoi(td, 6)
    b = pd.DataFrame({"td": td, "k": k})
    assert (b.groupby("td")["k"].nunique() == 1).all()
    assert sorted(b["k"].unique()) == list(range(6))
    assert (b.groupby("k")["td"].min().iloc[:-1].to_numpy() > b.groupby("k")["td"].max().iloc[1:].to_numpy()).all()  # cũ trước
    assert b["k"].value_counts().between(31_692 / 6 * 0.97, 31_692 / 6 * 1.03).all()


def test_chia_khoi_tinh_tay():
    assert rf.chia_khoi([9, 9, 8, 7, 7, 6], 3).tolist() == [0, 0, 1, 1, 1, 2] or rf.chia_khoi([9, 9, 8, 7, 7, 6], 3).tolist() == [0, 0, 1, 2, 2, 2]
    with pytest.raises(ValueError):
        rf.chia_khoi([1, 1, 2], 3)


def test_cua_so_mo_rong_hoc_truoc_cham_sau(nguon, nho):
    cs = nguon.cua_so("t1", nho)
    assert len(cs) == 5
    for (Xh, _, Xk, _, mt), (X2, *_) in zip(cs, cs[1:]):
        assert nguon.mo_ta.loc[Xh.index, "timedelta"].min() > mt["timedelta"].max()
        assert set(X2.index) == set(Xh.index) | set(Xk.index)


# ---------- Cấu hình ----------
def test_cau_hinh_nhap_du_mo_hinh(nhap):
    ma = set(nhap["mo_hinh"])
    assert {"M0", "M0b", "M1", "M1b", *(f"M{i}" for i in range(2, 14)), "M10b", "M10c", "M9_05"} <= ma
    assert nhap["ban_nhap"] is True and nhap["mo_hinh"]["M9"]["tau"] != 0.5
    assert nhap["mo_hinh"]["M9"] | {"tau": 0.5} == nhap["mo_hinh"]["M9_05"]
    dung = {m for c in nhap["kiem_dinh"]["cap"] + nhap["ablation"] for m in (c["a"], c["b"])}
    assert dung <= ma and len(nhap["kiem_dinh"]["cap"]) == 6
    assert "E1" not in json.dumps(nhap) and nhap["bo_dac_trung"] == "FS0"


def test_mo_hinh_khoa_trung_quy_trinh_cv(nhap):
    """M10 với T khóa cho đúng dự đoán của MoHinhHieuChinh học trên toàn train: cùng T, cùng mô hình nền."""
    X, y = split.doc_phan("train")
    goc = MoHinhHieuChinh(lambda: QuyTrinhPhanLoai("equal_frequency", 3)).fit(X, y)
    m = lc.MoHinhKhoa(nhap["mo_hinh"]["M10"]).fit(X, y)
    assert goc.hieu_chinh_.T_ == pytest.approx(nhap["mo_hinh"]["M10"]["hieu_chinh"]["T"], rel=1e-9)
    lp = goc.log_xac_suat(X.iloc[:500])
    np.testing.assert_allclose(m.log_odds(X.iloc[:500]), lp[:, 1] - lp[:, 0], rtol=1e-8)


def test_alpha_ty_le(nhap):
    """alpha nhân đúng tỷ lệ cỡ phần học; mô hình chính giữ nguyên; không có ở test ngẫu nhiên."""
    a, n = nhap["mo_hinh"]["M7"]["alpha"], nhap["so_bai_chon_tham_so"]
    m = rf.cac_mo_hinh("t1", nhap, n // 2)
    assert n == 31_714 and m["M7_alpha_ty_le"].nen.alpha == pytest.approx(a / 2) and m["M7"].nen.alpha == a
    assert set(m) == {*nhap["t1"]["mo_hinh"], "M10_hoc_lai_T", "M9_hoc_lai_T", "M7_alpha_ty_le"}
    assert set(rf.cac_mo_hinh("test", nhap, n)) == set(nhap["mo_hinh"])


def test_nhan_theo_tau():
    z = np.array([-0.1, 0.0, 0.02, 0.04])
    assert lc.nhan_theo_tau(z, 0.5).tolist() == [0, 1, 1, 1]
    assert lc.nhan_theo_tau(z, 0.508).tolist() == [0, 0, 0, 1]


@pytest.mark.parametrize("m", [{"loai": "la"}, {"loai": "gaussian", "tien_xu_ly": "goc"}])
def test_cau_hinh_thieu_thi_bao_loi(m):
    with pytest.raises((ValueError, KeyError)):
        lc.tao_nen(m)
