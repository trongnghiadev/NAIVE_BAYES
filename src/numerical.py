"""Tính toán ổn định số: Log-Sum-Exp, tích trực tiếp để đối chứng, tham chiếu mpmath (đề cương 4.3).

Đây là nơi DUY NHẤT cài đặt Log-Sum-Exp và log_softmax; các mô hình đều gọi từ đây.

Quy ước:
* Điểm log là mảng n x L (n mẫu, L lớp); thừa số hợp lý là mảng n x d x L.
* Kết quả giữ kiểu float32 hoặc float64 của đầu vào. tich_truc_tiep và cong_log báo lỗi khi hai
  đầu vào khác kiểu, vì NumPy sẽ âm thầm nâng float32 lên float64 và làm phép đo mất ý nghĩa.
"""

import warnings

import mpmath
import numpy as np

KIEU_SO = (np.float32, np.float64)
CHU_SO_MPMATH = 50


# ---------- Miền log ----------
def _diem_hop_le(s):
    """Mảng n x L kiểu float32/float64. -inf là hợp lệ (xác suất 0); NaN và +inf thì không."""
    s = np.asarray(s)
    if s.dtype not in KIEU_SO:
        s = s.astype(np.float64)
    if s.ndim != 2 or s.shape[1] == 0:
        raise ValueError(f"Điểm log phải là mảng n x L, nhận kích thước {s.shape}")
    if np.isnan(s).any() or np.isposinf(s).any():
        raise ValueError("Điểm log có NaN hoặc +inf")
    return s


def _dich_max(s):
    """(m, d): m là điểm lớn nhất mỗi hàng, d = s - m <= 0. Hàng toàn -inf: m = 0 để tránh inf - inf."""
    m = s.max(axis=1, keepdims=True)
    m = np.where(np.isneginf(m), s.dtype.type(0), m)
    return m, s - m


def log_sum_exp(s):
    """L = m + log tổng_c exp(s_c - m), m = max_c s_c; trả về n số.

    Sau khi trừ m, số hạng lớn nhất luôn là exp(0) = 1 nên tổng nằm trong [1, L]: không tràn số
    trên, không về 0. Hàng toàn -inf là tổng của các số 0, nên trả về -inf.
    """
    s = _diem_hop_le(s)
    m, d = _dich_max(s)
    with np.errstate(divide="ignore"):  # log(0) chỉ xảy ra ở hàng toàn -inf
        return (m + np.log(np.exp(d).sum(axis=1, keepdims=True)))[:, 0]


def log_softmax(s, du_phong=None):
    """log P(c|x) = s_c - LSE(s), mỗi hàng một mẫu.

    Tính bằng d_c - log tổng exp(d), không cộng m vào rồi lại trừ m ra, nên không mất chữ số khi
    |m| lớn. Hàng có mọi điểm bằng -inf thì không xác định (0/0): mặc định báo ValueError. du_phong
    là log xác suất tiên nghiệm (L số): nếu có, các hàng đó nhận giá trị này kèm RuntimeWarning.
    """
    s = _diem_hop_le(s)
    rong = np.isneginf(s).all(axis=1)
    if rong.any() and du_phong is None:
        raise ValueError(f"{rong.sum()} mẫu có mọi điểm log bằng -inf, không xác định được hậu nghiệm")
    _, d = _dich_max(s)
    with np.errstate(divide="ignore", invalid="ignore"):  # chỉ các hàng rong, được thay ngay bên dưới
        ra = d - np.log(np.exp(d).sum(axis=1, keepdims=True))
    if rong.any():
        warnings.warn(f"{rong.sum()} mẫu có mọi điểm log bằng -inf, dùng xác suất tiên nghiệm",
                      RuntimeWarning, stacklevel=2)
        ra[rong] = np.asarray(du_phong, dtype=s.dtype)
    return ra


# ---------- Gộp các thừa số: nhân trực tiếp và cộng log ----------
def _cung_kieu(a, b):
    a, b = np.asarray(a), np.asarray(b)
    if a.dtype not in KIEU_SO or a.dtype != b.dtype:
        raise TypeError(f"Cần hai đầu vào cùng kiểu float32 hoặc float64, nhận {a.dtype} và {b.dtype}")
    return a, b


def tich_truc_tiep(tien_nghiem, hop_ly):
    """P(c) * tích_i P(x_i|c), nhân lần lượt từng đặc trưng, đúng kiểu số của đầu vào.

    tien_nghiem: L số; hop_ly: n x d x L. Trả về n x L. Cách này underflow khi tích nhỏ hơn số
    dương nhỏ nhất của kiểu; nó chỉ dùng để đối chứng, không mô hình nào dùng để dự đoán.
    """
    q, f = _cung_kieu(tien_nghiem, hop_ly)
    q = np.tile(q, (f.shape[0], 1))
    for j in range(f.shape[1]):
        q = q * f[:, j]
    assert q.dtype == f.dtype
    return q


def cong_log(log_tien_nghiem, log_hop_ly):
    """s_c = log P(c) + tổng_i log P(x_i|c), cộng lần lượt cùng thứ tự và kiểu số với tich_truc_tiep."""
    s, f = _cung_kieu(log_tien_nghiem, log_hop_ly)
    s = np.tile(s, (f.shape[0], 1))
    for j in range(f.shape[1]):
        s = s + f[:, j]
    assert s.dtype == f.dtype
    return s


def chuan_hoa_tich(q):
    """q_c / tổng_c q_c; hàng có mọi tích bằng 0 cho NaN (0/0), không che đi."""
    q = np.asarray(q)
    with np.errstate(invalid="ignore"):
        ra = q / q.sum(axis=1, keepdims=True)
    assert ra.dtype == q.dtype
    return ra


def log_nho_nhat(kieu):
    """log của mức mà số thực dương nằm tại đó hoặc nhỏ hơn bị làm tròn thành 0 trong kiểu này.

    Số dương nhỏ nhất (dưới chuẩn) của float64 là 2^-1074, của float32 là 2^-149. Làm tròn đến số
    gần nhất nên mức về 0 là một nửa số đó: 2^-1075 và 2^-150, tức log bằng -745,13 và -103,97.
    """
    return float(np.log2(np.finfo(kieu).smallest_subnormal) - 1) * np.log(2)


# ---------- Tham chiếu độ chính xác cao ----------
def diem_mpmath(log_tien_nghiem, log_hop_ly):
    """s_c bằng mpmath, 50 chữ số. Đầu vào là mảng object chứa mpf (hoặc float, coi là số đúng)."""
    with mpmath.workdps(CHU_SO_MPMATH):
        return np.array([[mpmath.fsum([p, *cot]) for p, cot in zip(log_tien_nghiem, mau.T)]
                         for mau in np.asarray(log_hop_ly, dtype=object)], dtype=object)


def log_softmax_mpmath(s):
    """(log P(c|x), P(c|x)) bằng mpmath, rồi làm tròn một lần về float64.

    Số mũ của mpmath không bị chặn nên tính thẳng theo định nghĩa, không cần dịch max.
    """
    with mpmath.workdps(CHU_SO_MPMATH):
        log_p, p = [], []
        for hang in s:
            e = [mpmath.exp(v) for v in hang]
            tong = mpmath.fsum(e)
            p.append([float(v / tong) for v in e])
            log_p.append([float(v - mpmath.log(tong)) for v in hang])
    return np.array(log_p), np.array(p)
