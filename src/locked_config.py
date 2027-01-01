"""Cấu hình khóa: dựng mô hình từ configs/khoa.json và kiểm tra mã nguồn đúng bản đã khóa.

Mọi tham số của mô hình đọc từ JSON; thiếu khóa nào thì báo KeyError, không có giá trị mặc định ngầm. Image
không có lệnh git nên việc "mã đang chạy trùng với tag" được kiểm tra bằng bản kê SHA-256 (khoa_manifest.json)
do khoa.py sinh ra ngay trước khi commit và gắn tag. Bản kê chỉ phát hiện thay đổi so với chính nó; muốn chắc
bản kê cũng không bị sửa thì so với tag bằng git trên máy, lệnh ghi trong README.

Nếu sau khi khóa mới phát hiện lỗi MÃ: giữ nguyên tag và bản kê gốc, sửa đúng chỗ lỗi, lập bản kê bổ sung kèm lý
do (khoa.py --bo-sung) rồi gắn tag thứ hai. Mọi file trong configs/ vẫn phải trùng bản gốc. Bản kê không biết một
hằng số trong src/ có bị đổi hay không, nên phải xem khác biệt giữa hai tag bằng git trước khi chấm tiếp.
"""

import hashlib
import json

import numpy as np

from calibration import Isotonic, KhongHieuChinh, MoHinhHieuChinh, Platt, Temperature, log_odds, log_p_tu_log_odds
from categorical_nb import QuyTrinhPhanLoai
from data import GOC_REPO
from evaluation import LopDaSo, QuyTrinh, XacSuatCoDinh
from feature_selection import QuyTrinhChonBien
from mixed_nb import NaiveBayesHonHop
from naive_bayes import GaussianNB
from preprocessing import TienXuLySo
from run_mixed_controls import LogisticSklearn, RungNgauNhien
from split import TAG_KHOA, co_tag_khoa

TEN_KHOA, TEN_MANIFEST, TEN_BO_SUNG = "khoa.json", "khoa_manifest.json", "khoa_manifest_2.json"
TAG_BO_SUNG = TAG_KHOA + "-2"
FILE_MOI_TRUONG = ("requirements.txt", "Dockerfile", "compose.yaml")


# ---------- Dựng mô hình ----------
def tao_nen(m):
    """Mô hình nền chưa fit, theo m["loai"]."""
    loai = m["loai"]
    if loai == "lop_da_so":
        return LopDaSo()
    if loai == "xac_suat_co_dinh":
        return XacSuatCoDinh()
    if loai == "gaussian":
        return QuyTrinh(TienXuLySo(m["tien_xu_ly"]), GaussianNB(m["var_smoothing"]))
    if loai == "categorical":
        ch = (m["kieu"], m["so_khoang"], m["alpha"])
        if "chon_bien" in m:
            return QuyTrinhChonBien(m["chon_bien"]["k"], *ch, m["chon_bien"]["cach"])
        return QuyTrinhPhanLoai(*ch)
    if loai == "hon_hop":
        return NaiveBayesHonHop(m["alpha"], m["var_smoothing"], so_khoang=m["so_khoang"], nguong_lap=m["nguong_lap"])
    if loai == "logistic":
        return QuyTrinh(TienXuLySo(m["tien_xu_ly"]), LogisticSklearn(m["C"], m["so_vong"]))
    if loai == "rung_ngau_nhien":
        return QuyTrinh(TienXuLySo(m["tien_xu_ly"]), RungNgauNhien(m["so_cay"], m["mau_moi_la"], m["seed"]))
    raise ValueError(f"Loại mô hình không hợp lệ: {loai!r}")


def tao_hieu_chinh(h):
    """Bộ hiệu chỉnh với tham số đã khóa, không fit gì."""
    if h is None:
        return KhongHieuChinh()
    if h["cach"] == "temperature":
        ra = Temperature()
        ra.T_ = h["T"]
    elif h["cach"] == "platt":
        ra = Platt()
        ra.A_, ra.B_ = h["A"], h["B"]
    elif h["cach"] == "isotonic":
        ra = Isotonic()
        ra.moc_z_, ra.moc_p_ = np.array(h["moc_z"]), np.array(h["moc_p"])
    else:
        raise ValueError(f"Cách hiệu chỉnh không hợp lệ: {h['cach']!r}")
    return ra


class MoHinhKhoa:
    """Mô hình nền học trên phần học; hiệu chỉnh và ngưỡng tau lấy nguyên từ cấu hình.

    hoc_lai_T: thay T đã khóa bằng T học lại trong phần học, qua 5 fold trong (phân tích phụ của T1, T2).
    """

    def __init__(self, m, hoc_lai_T=False):
        self.tau = m["tau"]
        self.hoc_lai_T = hoc_lai_T
        if hoc_lai_T:
            if m["hieu_chinh"]["cach"] != "temperature":
                raise ValueError("Chỉ học lại T cho mô hình dùng Temperature Scaling")
            self.nen = MoHinhHieuChinh(lambda: tao_nen(m), "temperature")
            self.hieu_chinh = KhongHieuChinh()  # MoHinhHieuChinh đã hiệu chỉnh bên trong
        else:
            self.nen, self.hieu_chinh = tao_nen(m), tao_hieu_chinh(m["hieu_chinh"])
        self.chi_nhan = getattr(self.nen, "chi_nhan", False)

    def fit(self, X, y):
        self.nen.fit(X, y)
        return self

    def log_odds(self, X):
        """log-odds sau hiệu chỉnh. M0 chỉ cho nhãn nên trả về +inf hoặc -inf."""
        z = log_odds(self.nen, X)
        if type(self.hieu_chinh) is KhongHieuChinh:
            return z
        lp = self.hieu_chinh.log_xac_suat(z)
        return lp[:, 1] - lp[:, 0]


def nhan_theo_tau(z, tau):
    """1 khi P(1|x) >= tau. tau = 0,5 xét trực tiếp z >= 0, như evaluation.chi_so."""
    z = np.asarray(z, dtype=np.float64)
    return (z >= 0 if tau == 0.5 else np.exp(log_p_tu_log_odds(z)[:, 1]) >= tau).astype(int)


# ---------- Bản kê SHA-256 ----------
def sha256_van_ban(duong_dan):
    """SHA-256 sau khi đưa CRLF về LF, để bản kê không phụ thuộc cách git đổi ký tự xuống dòng trên Windows."""
    return hashlib.sha256(duong_dan.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def tinh_manifest(goc=GOC_REPO):
    """{đường dẫn: SHA-256} của src/, configs/ (trừ các bản kê) và ba file môi trường."""
    file = [*(goc / "src").rglob("*.py"), *(f for f in (goc / "configs").rglob("*") if f.is_file()),
            *(goc / t for t in FILE_MOI_TRUONG)]
    return {f.relative_to(goc).as_posix(): sha256_van_ban(f) for f in sorted(file) if f.name not in (TEN_MANIFEST, TEN_BO_SUNG)}


def ten_manifest_hien_hanh(goc=GOC_REPO):
    return TEN_BO_SUNG if (goc / "configs" / TEN_BO_SUNG).exists() else TEN_MANIFEST


def doc_manifest(goc, ten):
    return json.loads((goc / "configs" / ten).read_text(encoding="utf-8"))


def khac_manifest(goc=GOC_REPO, ten=TEN_MANIFEST):
    """Danh sách file bị sửa, thêm hoặc xóa so với bản kê."""
    ke = doc_manifest(goc, ten)["sha256"]
    nay = tinh_manifest(goc)
    return sorted([f"{f}: đã sửa" for f in ke.keys() & nay.keys() if ke[f] != nay[f]] +
                  [f"{f}: đã xóa" for f in ke.keys() - nay.keys()] + [f"{f}: mới thêm" for f in nay.keys() - ke.keys()])


def kiem_tra_bo_sung(goc=GOC_REPO):
    """Bản kê bổ sung phải có tag thứ hai, có lý do, gắn với đúng bản gốc và giữ nguyên mọi file trong configs/."""
    goc_ke, moi = doc_manifest(goc, TEN_MANIFEST)["sha256"], doc_manifest(goc, TEN_BO_SUNG)
    if not co_tag_khoa(goc, TAG_BO_SUNG):
        raise PermissionError(f"Có {TEN_BO_SUNG} nhưng repo chưa có tag '{TAG_BO_SUNG}'")
    if not moi["ly_do"].strip() or moi["sha256_manifest_goc"] != sha256_van_ban(goc / "configs" / TEN_MANIFEST):
        raise PermissionError(f"{TEN_BO_SUNG} thiếu lý do hoặc không gắn với bản kê gốc")
    cau_hinh = [{f: h for f, h in k.items() if f.startswith("configs/")} for k in (goc_ke, moi["sha256"])]
    if cau_hinh[0] != cau_hinh[1]:
        raise PermissionError("Bản kê bổ sung chỉ được sửa mã, không được đổi configs/")


def doc_cau_hinh_khoa(goc=GOC_REPO):
    """Cấu hình khóa, chỉ khi ĐỦ mọi điều kiện; thiếu điều kiện nào thì PermissionError nói rõ."""
    if not co_tag_khoa(goc):
        raise PermissionError(f"Repo chưa có tag '{TAG_KHOA}': chưa được chấm")
    khoa = goc / "configs" / TEN_KHOA
    if not khoa.is_file() or not (goc / "configs" / TEN_MANIFEST).is_file():
        raise PermissionError(f"Thiếu configs/{TEN_KHOA} hoặc configs/{TEN_MANIFEST}")
    ten = ten_manifest_hien_hanh(goc)
    if ten == TEN_BO_SUNG:
        kiem_tra_bo_sung(goc)
    if loi := khac_manifest(goc, ten):
        raise PermissionError("Mã hoặc cấu hình khác bản đã khóa:\n  " + "\n  ".join(loi))
    ch = json.loads(khoa.read_text(encoding="utf-8"))
    if ch["ban_nhap"]:
        raise PermissionError(f"configs/{TEN_KHOA} là bản nháp")
    return ch
