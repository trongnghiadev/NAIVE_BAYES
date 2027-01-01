"""Hiệu chỉnh xác suất từ log-odds z của mô hình: Temperature Scaling, Platt và isotonic (đề cương 5.1).

Mỗi bộ hiệu chỉnh có fit(z, y) và log_xac_suat(z) trả về mảng n x 2 gồm log P(0), log P(1). Thêm
cách mới chỉ cần một lớp cùng giao diện và một dòng trong CACH.

MoHinhHieuChinh tạo z bằng kiểm định chéo BÊN TRONG phần học được đưa vào fit, nên khi chạy trong
chay_cv, fold kiểm định bên ngoài không tham gia ước lượng T, A, B.
"""

import numpy as np
from sklearn.model_selection import StratifiedKFold

from optimization import TRONG_KHOANG, XATOL, brent_co_chan
from split import SEED, SO_FOLD

MIEN_LOG_T = (-2, 3)  # log10(T), đề cương 5.1
MAX_LAP_NEWTON, DUNG_SAI_NEWTON = 100, 1e-10
CHAN_ISOTONIC = 1e-6  # xác suất của isotonic nằm trong [1e-6, 1 - 1e-6]


def log_p_tu_log_odds(z):
    """log P(0) = -log(1 + e^z), log P(1) = -log(1 + e^-z); logaddexp không tràn số khi |z| lớn."""
    z = np.asarray(z, dtype=np.float64)
    return np.column_stack([-np.logaddexp(0, z), -np.logaddexp(0, -z)])


def mat_mat(z, y):
    """Log Loss theo log-odds: trung bình log(1 + e^z) - y z."""
    return np.mean(np.logaddexp(0, z) - y * z)


def _kiem_tra(z, y):
    z, y = np.asarray(z, dtype=np.float64), np.asarray(y)
    if z.shape != y.shape or z.ndim != 1 or not np.isfinite(z).all() or set(np.unique(y)) != {0, 1}:
        raise ValueError("Cần z hữu hạn, y gồm đủ hai nhãn 0 và 1, cùng độ dài")
    return z, y


class KhongHieuChinh:
    """Giữ nguyên xác suất của mô hình, để đi cùng một quy trình với các cách khác."""

    def fit(self, z, y):
        return self

    def log_xac_suat(self, z):
        return log_p_tu_log_odds(z)


class Temperature(KhongHieuChinh):
    """p = sigmoid(z / T). T tìm bằng Brent trên log10(T), miền [-2, 3].

    Log Loss là hàm lồi theo b = 1/T, vì mỗi số hạng log(1 + e^(bz)) - ybz lồi theo b. Đổi biến đơn
    điệu b = 10^-t giữ tính đơn đỉnh, nên ở đây không cần khảo sát lưới trước khi gọi Brent.

    T > 0 không đổi thứ tự của z và không đổi dấu của z, nên ROC-AUC và nhãn ở ngưỡng 0,5 giữ nguyên.
    """

    def __init__(self, xatol=XATOL):
        self.xatol = xatol

    def fit(self, z, y):
        z, y = _kiem_tra(z, y)
        k = brent_co_chan(lambda t: mat_mat(z / 10.0 ** t, y), *MIEN_LOG_T, self.xatol)
        if k.trang_thai != TRONG_KHOANG:
            raise RuntimeError(f"Không tìm được T trong miền {MIEN_LOG_T}: {k}")
        self.T_, self.so_lan_goi_ = 10.0 ** k.x, k.so_lan_goi
        return self

    def log_xac_suat(self, z):
        return log_p_tu_log_odds(np.asarray(z) / self.T_)


class Platt(KhongHieuChinh):
    """p = sigmoid(A z + B), A và B cực tiểu hóa Log Loss bằng phương pháp Newton.

    Hàm lồi hai biến, có gradient G và Hessian H tường minh; mỗi bước giải H d = G rồi giảm một nửa
    bước đi cho tới khi Log Loss không tăng. B dời ngưỡng nên nhãn có thể đổi; A > 0 thì ROC-AUC
    không đổi. Nhãn đích là 0/1, không dùng phép làm trơn nhãn trong bài gốc của Platt.
    """

    def fit(self, z, y):
        z, y = _kiem_tra(z, y)
        z0, z1 = z[y == 0], z[y == 1]
        if z0.max() <= z1.min() or z1.max() <= z0.min():
            raise RuntimeError("Hai lớp tách được hoàn toàn theo z: Log Loss không có cực tiểu hữu hạn")
        U, w = np.column_stack([z, np.ones(len(z))]), np.array([1.0, 0.0])
        f = mat_mat(U @ w, y)
        for lap in range(MAX_LAP_NEWTON):
            p = np.exp(-np.logaddexp(0, -(U @ w)))
            G, H = U.T @ (p - y) / len(y), (U.T * (p * (1 - p))) @ U / len(y)
            if np.abs(G).max() <= DUNG_SAI_NEWTON * max(1, np.abs(z).max()):
                self.A_, self.B_, self.so_buoc_ = w[0], w[1], lap
                return self
            d, he_so = np.linalg.solve(H, G), 1.0
            while (moi := mat_mat(U @ (w - he_so * d), y)) > f + 1e-15 and he_so > 1e-10:
                he_so /= 2
            w, f = w - he_so * d, moi
        raise RuntimeError("Platt không hội tụ")

    def log_xac_suat(self, z):
        return log_p_tu_log_odds(self.A_ * np.asarray(z) + self.B_)


def pava(tong, so_bai):
    """Hàm bậc thang không giảm gần nhất theo bình phương nhỏ nhất (Pool Adjacent Violators).

    tong, so_bai: số bài Popular và số bài của từng nhóm, z tăng dần. Trả về danh sách khối
    [giá trị, nhóm đầu, nhóm cuối]. Khối mới thấp hơn hoặc bằng khối trước thì gộp hai khối, lấy tỷ lệ chung.
    """
    khoi = []
    for i, (t, n) in enumerate(zip(tong, so_bai)):
        khoi.append([t, n, i, i])
        while len(khoi) > 1 and khoi[-2][0] * khoi[-1][1] >= khoi[-1][0] * khoi[-2][1]:
            t2, n2, _, cuoi = khoi.pop()
            khoi[-1] = [khoi[-1][0] + t2, khoi[-1][1] + n2, khoi[-1][2], cuoi]
    return [[t / n, a, b] for t, n, a, b in khoi]


class Isotonic(KhongHieuChinh):
    """p = g(z), g là hàm không giảm bất kỳ, học bằng PAVA. Phi tham số: không giả định dạng sigmoid.

    Giữa hai khối, g được nối thẳng theo z; ngoài miền đã học thì giữ giá trị ở đầu mút, như scikit-learn.
    Khối ngoài cùng có thể có tỷ lệ 0 hoặc 1, khi đó một bài đoán sai cho Log Loss vô hạn, nên g bị chặn
    trong [1e-6, 1 - 1e-6]. Trong một khối mọi z có cùng p: thứ hạng có thể mất, ROC-AUC đổi nhẹ.
    """

    def fit(self, z, y):
        z, y = _kiem_tra(z, y)
        v, nhom = np.unique(z, return_inverse=True)
        khoi = pava(np.bincount(nhom, weights=y).tolist(), np.bincount(nhom).tolist())
        self.moc_z_ = v[[i for _, a, b in khoi for i in (a, b)]]
        self.moc_p_ = np.clip([p for p, _, _ in khoi for _ in range(2)], CHAN_ISOTONIC, 1 - CHAN_ISOTONIC)
        self.so_khoi_ = len(khoi)
        return self

    def log_xac_suat(self, z):
        p = np.interp(np.asarray(z, dtype=np.float64), self.moc_z_, self.moc_p_)
        return np.column_stack([np.log1p(-p), np.log(p)])


CACH = {"khong": KhongHieuChinh, "temperature": Temperature, "platt": Platt, "isotonic": Isotonic}


def log_odds(mo_hinh, X):
    lp = mo_hinh.log_xac_suat(X)
    return lp[:, 1] - lp[:, 0]


def fold_trong(X, y):
    """5 fold phân tầng bên trong một phần học, seed cố định."""
    return list(StratifiedKFold(SO_FOLD, shuffle=True, random_state=SEED).split(X, y))


class MoHinhHieuChinh:
    """Mô hình nền kèm hiệu chỉnh, coi như một mô hình: cả hai chỉ học từ phần được đưa vào fit.

    1. Chia phần học thành 5 fold trong; mỗi bài nhận z từ mô hình nền không thấy bài đó khi học.
    2. Fit bộ hiệu chỉnh trên các z này.
    3. Học lại mô hình nền trên toàn phần học. Dự đoán: z của mô hình này đi qua bộ hiệu chỉnh.

    chinh_nen(X, y, cac_fold) nếu có sẽ trả về hàm tạo mô hình nền với tham số chọn trên các fold
    trong, dùng cho cấu hình có alpha tối ưu.
    """

    def __init__(self, tao, cach="temperature", chinh_nen=None):
        self.tao, self.cach, self.chinh_nen = tao, cach, chinh_nen

    def fit(self, X, y):
        trong = fold_trong(X, y)
        self.tao_ = self.chinh_nen(X, y, trong) if self.chinh_nen else self.tao
        self.hieu_chinh_ = CACH[self.cach]()
        if self.cach != "khong":
            z = np.full(len(X), np.nan)
            for hoc, kd in trong:
                z[kd] = log_odds(self.tao_().fit(X.iloc[hoc], y.iloc[hoc]), X.iloc[kd])
            self.hieu_chinh_.fit(z, y.to_numpy())
        self.nen_ = self.tao_().fit(X, y)
        return self

    def log_xac_suat(self, X):
        return self.hieu_chinh_.log_xac_suat(log_odds(self.nen_, X))
