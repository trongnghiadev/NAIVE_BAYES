"""Tìm cực tiểu một chiều không dùng đạo hàm: Grid Search, Golden Section, Brent (đề cương 4.4).

Brent ở đây là phương pháp tìm CỰC TIỂU trên một đoạn (kết hợp parabol và khoảng vàng), khác với
phương pháp Brent tìm NGHIỆM phương trình f(x) = 0 (kết hợp chia đôi, cát tuyến và nội suy ngược).

Mọi phương pháp đếm số lần gọi hàm thật, không dùng lại giá trị cũ, và trả về điểm tốt nhất ĐÃ được
tính. Trạng thái chỉ nói điều kiểm tra được:

* "cực tiểu trong khoảng": nghiệm không sát hai đầu. Đây là một cực tiểu địa phương, không phải
  khẳng định toàn cục; muốn biết có vùng khác thấp hơn hay không phải khảo sát lưới.
* "sát biên": nghiệm cách một đầu không quá 2 * xatol, giá trị thấp hơn có thể nằm ngoài khoảng.
* "hết số lần lặp": dừng vì đủ max_lap, chưa đạt xatol.
"""

import math
from dataclasses import dataclass, field

import numpy as np

TRONG_KHOANG, SAT_BIEN, HET_LAP = "cực tiểu trong khoảng", "sát biên", "hết số lần lặp"
TY_LE_VANG = (math.sqrt(5) - 1) / 2  # 0,618...; nghiệm dương của g^2 = 1 - g
CAN_EPS = math.sqrt(np.finfo(np.float64).eps)
XATOL, MAX_LAP = 1e-3, 100
SO_BUOC_MO_RONG = 4  # số điểm lưới thêm vào khi điểm tốt nhất nằm ở đầu miền


@dataclass
class KetQuaToiUu:
    """x: điểm tốt nhất đã tính; f: giá trị tại đó; vet: mọi cặp (x, f) theo thứ tự gọi."""

    x: float
    f: float
    trang_thai: str
    vet: list = field(repr=False)

    @property
    def so_lan_goi(self):
        return len(self.vet)


class DemHam:
    """Bọc hàm mục tiêu: ghi lại mọi lần gọi, từ chối NaN. +inf hợp lệ, coi như rất tệ."""

    def __init__(self, ham):
        self.ham, self.vet = ham, []

    def __call__(self, x):
        v = float(self.ham(x))
        if math.isnan(v):
            raise ValueError(f"Hàm mục tiêu trả về NaN tại {x}")
        self.vet.append((x, v))
        return v


def _kiem_tra(a, b, xatol, max_lap):
    if not (math.isfinite(a) and math.isfinite(b) and a < b and xatol > 0 and max_lap >= 1):
        raise ValueError(f"Cần a < b hữu hạn, xatol > 0, max_lap >= 1: {a}, {b}, {xatol}, {max_lap}")


def _ket_qua(dem, a, b, xatol, hoi_tu):
    x, f = min(dem.vet, key=lambda c: c[1])
    sat = min(x - a, b - x) <= 2 * xatol
    return KetQuaToiUu(x, f, HET_LAP if not hoi_tu else SAT_BIEN if sat else TRONG_KHOANG, dem.vet)


# ---------- Ba phương pháp ----------
def tim_luoi(ham, luoi):
    """Grid Search: tính mọi điểm của lưới tăng dần. Điểm tốt nhất ở đầu lưới thì là "sát biên"."""
    luoi = [float(t) for t in luoi]
    if len(luoi) < 2 or np.any(np.diff(luoi) <= 0):
        raise ValueError("Lưới phải tăng dần và có ít nhất 2 điểm")
    dem = DemHam(ham)
    gia_tri = [dem(t) for t in luoi]
    i = int(np.argmin(gia_tri))
    return KetQuaToiUu(luoi[i], gia_tri[i], SAT_BIEN if i in (0, len(luoi) - 1) else TRONG_KHOANG, dem.vet)


def khoang_vang(ham, a, b, xatol=XATOL, max_lap=MAX_LAP):
    """Golden Section Search trên [a, b], dừng khi khoảng còn lại không dài quá xatol.

    Hai điểm trong c < d chia khoảng theo tỷ lệ vàng g. Nếu f(c) < f(d) thì cực tiểu của hàm đơn
    đỉnh nằm trong [a, d], ngược lại trong [c, b]. Vì g^2 = 1 - g, một trong hai điểm cũ nằm đúng
    vị trí chia của khoảng mới, nên mỗi bước chỉ gọi thêm MỘT lần hàm và khoảng co lại g lần.
    """
    _kiem_tra(a, b, xatol, max_lap)
    dem, dau, cuoi = DemHam(ham), a, b
    c, d = b - TY_LE_VANG * (b - a), a + TY_LE_VANG * (b - a)
    fc, fd = dem(c), dem(d)
    lap = 0
    while b - a > xatol and lap < max_lap:
        if fc < fd:
            b, d, fd = d, c, fc
            c = b - TY_LE_VANG * (b - a)
            fc = dem(c)
        else:
            a, c, fc = c, d, fd
            d = a + TY_LE_VANG * (b - a)
            fd = dem(d)
        lap += 1
    return _ket_qua(dem, dau, cuoi, xatol, b - a <= xatol)


def _buoc_parabol(x, w, v, fx, fw, fv):
    """(p, q) với x + p/q là đỉnh của parabol qua ba điểm; q >= 0. q = 0 khi ba điểm thẳng hàng."""
    r, s = (x - w) * (fx - fv), (x - v) * (fx - fw)
    p, q = (x - v) * s - (x - w) * r, 2 * (s - r)
    return (-p, q) if q > 0 else (p, -q)


def brent_co_chan(ham, a, b, xatol=XATOL, max_lap=MAX_LAP):
    """Brent tìm cực tiểu trên [a, b], viết theo mô tả thuật toán của Brent (1973).

    Giữ ba điểm: x tốt nhất, w tốt nhì, v là w của bước trước. Mỗi bước thử đỉnh của parabol qua ba
    điểm. Bước parabol chỉ được nhận khi (1) nằm trong (a, b) và (2) ngắn hơn nửa bước trước nữa,
    để chuỗi bước chắc chắn co lại; nếu không thì đi một bước khoảng vàng vào phần dài hơn. Gần
    nghiệm trơn, parabol hội tụ nhanh hơn tuyến tính; gặp hàm xấu, thuật toán lùi về khoảng vàng.

    Hai điểm thử không bao giờ gần nhau hơn do_min = căn(eps)|x| + xatol/3, vì gần hơn thì hiệu của
    hai giá trị hàm chỉ còn là sai số làm tròn. Dừng khi cả hai đầu khoảng cách x không quá
    2 * do_min. Hai đầu a, b không bao giờ được tính.
    """
    _kiem_tra(a, b, xatol, max_lap)
    dem, dau, cuoi = DemHam(ham), a, b
    x = w = v = a + (1 - TY_LE_VANG) * (b - a)
    fx = fw = fv = dem(x)
    buoc = buoc_truoc = 0.0  # độ dời của bước vừa rồi và của bước trước nữa
    hoi_tu = False
    for _ in range(max_lap):
        giua, do_min = (a + b) / 2, CAN_EPS * abs(x) + xatol / 3
        if max(x - a, b - x) <= 2 * do_min:
            hoi_tu = True
            break
        dung_parabol = False
        if abs(buoc_truoc) > do_min:
            p, q = _buoc_parabol(x, w, v, fx, fw, fv)
            if abs(p) < abs(q * buoc_truoc / 2) and q * (a - x) < p < q * (b - x):
                dung_parabol = True
                buoc_truoc, buoc = buoc, p / q
                if min(x + buoc - a, b - x - buoc) < 2 * do_min:  # quá sát đầu khoảng: lùi vào giữa
                    buoc = do_min if giua >= x else -do_min
        if not dung_parabol:
            buoc_truoc = (a if x >= giua else b) - x
            buoc = (1 - TY_LE_VANG) * buoc_truoc
        u = x + (buoc if abs(buoc) >= do_min else do_min if buoc >= 0 else -do_min)
        fu = dem(u)
        if fu <= fx:
            a, b = (x, b) if u >= x else (a, x)
            v, w, x, fv, fw, fx = w, x, u, fw, fx, fu
        else:
            a, b = (u, b) if u < x else (a, u)
            if fu <= fw or w == x:
                v, w, fv, fw = w, u, fw, fu
            elif fu <= fv or v in (x, w):
                v, fv = u, fu
    return _ket_qua(dem, dau, cuoi, xatol, hoi_tu)


# ---------- Khảo sát lưới thưa rồi tinh chỉnh ----------
def khoang_cuc_tieu(luoi, gia_tri):
    """Các khoảng (trái, phải) quanh mọi cực tiểu nằm TRONG lưới.

    Các điểm kề nhau có giá trị bằng nhau được gộp thành một đoạn phẳng, để không bỏ sót cực tiểu
    rơi đúng giữa hai điểm lưới có cùng giá trị. Đoạn chạm đầu lưới không phải cực tiểu trong miền.
    """
    ra, i, n = [], 0, len(luoi)
    while i < n:
        j = i
        while j + 1 < n and gia_tri[j + 1] == gia_tri[i]:
            j += 1
        if i > 0 and j < n - 1 and gia_tri[i - 1] > gia_tri[i] < gia_tri[j + 1]:
            ra.append((luoi[i - 1], luoi[j + 1]))
        i = j + 1
    return ra


@dataclass
class KetQuaTimKiem:
    """Kết quả khảo sát lưới cộng tinh chỉnh.

    x, f: cực tiểu tốt nhất trong miền; None nếu miền không có cực tiểu trong. cuc_tieu: mọi cực tiểu
    tìm được, mỗi khoảng một bộ (x, f, số lần gọi khi tinh chỉnh), từ thấp đến cao. f_bien, x_bien:
    điểm lưới tốt nhất ở đầu miền nếu nó thấp hơn mọi điểm khác, kể cả sau khi mở rộng một lần.
    """

    x: float
    f: float
    trang_thai: str
    luoi: list = field(repr=False)
    tinh_chinh: list = field(repr=False)
    cuc_tieu: list = field(repr=False)
    x_bien: float = None
    f_bien: float = None

    @property
    def so_lan_goi_luoi(self):
        return len(self.luoi)

    @property
    def so_lan_goi(self):
        """Gồm cả chi phí khảo sát lưới."""
        return len(self.luoi) + sum(k.so_lan_goi for k in self.tinh_chinh)


def luoi_roi_tinh_chinh(ham, luoi, phuong_phap, xatol=XATOL, mo_rong=True):
    """Quy trình của đề cương 4.4: khảo sát lưới, tinh chỉnh từng khoảng cực tiểu, so với biên.

    phuong_phap(ham, a, b, xatol) là khoang_vang, brent_co_chan hoặc một lưới mịn. Điểm lưới tốt
    nhất nằm ở đầu miền thì nối thêm SO_BUOC_MO_RONG điểm về phía đó, đúng MỘT lần. Nếu sau đó nó
    vẫn ở đầu miền thì kết quả là "sát biên": x, f vẫn là cực tiểu địa phương tốt nhất trong miền,
    còn điểm ở biên được ghi riêng để người đọc tự đánh giá, không nhận là nghiệm.
    """
    vet = tim_luoi(ham, luoi).vet
    i, buoc = min(range(len(vet)), key=lambda k: vet[k][1]), vet[1][0] - vet[0][0]
    if mo_rong and i in (0, len(vet) - 1):
        dau = -1 if i == 0 else 1
        moc = vet[i][0]
        them = tim_luoi(ham, sorted(moc + dau * buoc * k for k in range(1, SO_BUOC_MO_RONG + 1))).vet
        vet = them + vet if dau < 0 else vet + them
    t, g = zip(*vet)
    khoang = khoang_cuc_tieu(t, g)
    tinh_chinh = [phuong_phap(ham, a, b, xatol) for a, b in khoang]
    # Điểm lưới trong khoảng cũng là ứng viên, vì bước tinh chỉnh có thể không tới được điểm thấp hơn nó
    cuc_tieu = sorted(
        (*min([(k.x, k.f)] + [c for c in vet if a < c[0] < b], key=lambda c: c[1]), k.so_lan_goi)
        for (a, b), k in zip(khoang, tinh_chinh))
    cuc_tieu.sort(key=lambda c: c[1])
    x, f = cuc_tieu[0][:2] if cuc_tieu else (None, None)
    f_bien, x_bien = min((g[0], t[0]), (g[-1], t[-1]))
    if x is None or f_bien < f:
        return KetQuaTimKiem(x, f, SAT_BIEN, vet, tinh_chinh, cuc_tieu, x_bien, f_bien)
    het = any(k.trang_thai == HET_LAP for k in tinh_chinh)
    return KetQuaTimKiem(x, f, HET_LAP if het else TRONG_KHOANG, vet, tinh_chinh, cuc_tieu)
