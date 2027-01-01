"""Bốn cách cộng n số dấu phẩy động (đề cương 5.2, mã N3).

Mọi hàm nhận mảng m x n (m dãy, mỗi dãy n số) kiểu float32 hoặc float64 và trả về m tổng CÙNG kiểu.
u là nửa khoảng cách từ 1 tới số kề nó: 2^-24 với float32, 2^-53 với float64. Chặn trên của sai số tuyệt đối,
chia cho u * tổng|x_i|, xấp xỉ: tuần tự n - 1; cộng cặp log2(n); Kahan 2, không phụ thuộc n.
"""

import math

import mpmath
import numpy as np

from numerical import CHU_SO_MPMATH, KIEU_SO


def _mang(x):
    x = np.asarray(x)
    if x.dtype not in KIEU_SO or x.ndim != 2 or x.shape[1] == 0 or not np.isfinite(x).all():
        raise ValueError("Cần mảng m x n hữu hạn, kiểu float32 hoặc float64")
    return x


def tuan_tu(x):
    """((x1 + x2) + x3) + ...: mỗi phép cộng làm tròn một lần, sai số dồn lại."""
    return np.add.accumulate(_mang(x), axis=1)[:, -1]


def cong_cap(x):
    """Cộng từng cặp kề nhau, rồi cộng các tổng nhận được, cho tới khi còn một số.

    Mỗi số chỉ đi qua khoảng log2(n) phép cộng thay vì n - 1.
    """
    x = _mang(x)
    while x.shape[1] > 1:
        n = x.shape[1] // 2 * 2
        x = np.concatenate([x[:, 0:n:2] + x[:, 1:n:2], x[:, n:]], axis=1)
    return x[:, 0]


def kahan(x):
    """Giữ thêm c, phần đã mất khi làm tròn ở bước trước, và trừ nó khỏi số hạng kế tiếp.

    t = s + y mất các chữ số cuối của y; (t - s) là phần của y đã thực sự được cộng, nên
    c = (t - s) - y là phần thiếu, đổi dấu. NumPy tính đúng thứ tự viết, không rút gọn c thành 0.
    """
    x = _mang(x)
    s, c = np.zeros(len(x), x.dtype), np.zeros(len(x), x.dtype)
    for cot in x.T:
        y = cot - c
        t = s + y
        c = (t - s) - y
        s = t
    return s


def fsum(x):
    """math.fsum: cộng chính xác tuyệt đối rồi làm tròn một lần về float64.

    Với đầu vào float32, kết quả được làm tròn thêm lần nữa về float32.
    """
    x = _mang(x)
    return np.array([math.fsum(h) for h in x.tolist()], dtype=np.float64).astype(x.dtype)


CACH_CONG = {"Tuần tự": tuan_tu, "Cộng cặp": cong_cap, "Kahan": kahan, "fsum": fsum}


def sai_so(x, tong):
    """(|tổng - đúng| / |đúng|, |tổng - đúng| / tổng|x_i|) của từng dãy; giá trị đúng tính bằng mpmath."""
    ra = []
    with mpmath.workdps(CHU_SO_MPMATH):
        for h, t in zip(_mang(x).tolist(), np.asarray(tong).tolist()):
            dung, tri_tuyet_doi = mpmath.fsum(h), mpmath.fsum(h, absolute=True)
            lech = abs(mpmath.mpf(t) - dung)
            ra.append((float(lech / abs(dung)) if dung else (0.0 if lech == 0 else math.inf),
                       float(lech / tri_tuyet_doi) if tri_tuyet_doi else 0.0))
    return np.array(ra).T
