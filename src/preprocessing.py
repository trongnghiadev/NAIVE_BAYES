"""Tiền xử lý biến số cho nhánh Gaussian: chuẩn hóa, Log1p, Yeo-Johnson (đề cương 3.5, 4.2).

Mỗi bộ biến đổi có fit và transform. fit CHỈ nhận phần học của fold; transform dùng lại tham số
đã học cho phần kiểm định. Biến nhị phân đi qua nguyên trạng.

Chạy: docker compose run --rm lab python src/preprocessing.py
Sinh: results/tien_xu_ly/ (chỉ dùng train)
"""

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar

from data import GOC_REPO, TU_DIEN, ghi_csv
from split import doc_fold, doc_phan

THU_MUC_KET_QUA = GOC_REPO / "results" / "tien_xu_ly"

# 44 biến số: mọi đặc trưng trừ hai nhóm 0/1 là chủ đề và ngày đăng. Danh sách cố định theo tên,
# nên cờ 0/1 thêm ở bộ FS1 cũng không bị coi là biến số.
BIEN_SO = [c for c, (nhom, _) in TU_DIEN.items() if nhom in (
    "Tiêu đề, nội dung, từ khóa", "Liên kết và đa phương tiện", "Thống kê từ khóa",
    "Thống kê bài tham chiếu", "LDA", "Cảm xúc và tính chủ quan")]

# 14 biến đếm hoặc lượt chia sẻ, không âm theo bản chất, cố định trong mục 3.5 của đề cương.
BIEN_LOG1P = [
    "n_tokens_content", "num_hrefs", "num_self_hrefs", "num_imgs", "num_videos",
    "kw_max_min", "kw_min_max", "kw_max_max", "kw_avg_max", "kw_max_avg", "kw_avg_avg",
    "self_reference_min_shares", "self_reference_max_shares", "self_reference_avg_sharess"]

XATOL_LAMBDA = 1.48e-8
SO_LAP_TOI_DA = 500
MU_TOI_DA = 300.0  # |số mũ| lớn nhất trên phần học: e^300 bình phương vẫn dưới max float64 (e^709)
NGUONG_LAMBDA_LON = 10  # chỉ để đánh dấu trong báo cáo, không đổi cách tính


# ---------- Hàm toán ----------
def la_hang(x):
    """Phương sai bằng 0 hoặc chỉ ở mức sai số làm tròn (cùng tiêu chí với scikit-learn).

    Trung bình của n số giống hệt nhau có thể lệch vài đơn vị cuối, khiến phương sai tính ra là
    một số dương cực nhỏ; chia cho nó sẽ khuếch đại nhiễu làm tròn.
    """
    n, eps = len(x), np.finfo(np.float64).eps
    tb, ps = np.mean(x), np.var(x)
    return bool(ps <= n * eps * ps + (n * tb * eps) ** 2)


def log1p_khong_am(X):
    """ln(1 + x) cho bảng gồm toàn giá trị không âm; có giá trị âm thì báo lỗi kèm tên biến."""
    am = X.columns[(X < 0).any()].tolist()
    if am:
        raise ValueError(f"Log1p không áp dụng cho biến có giá trị âm: {am}")
    return np.log1p(X)


def yeo_johnson(x, lam):
    """T_lambda(x) theo mục 4.2. x, lam là số thực hữu hạn.

    Đặt u = ln(1 + |x|) và mu = lam (x >= 0) hoặc 2 - lam (x < 0). Cả hai nhánh đều có dạng
    dấu(x) * (e^(mu*u) - 1) / mu. expm1 giữ chữ số có nghĩa khi mu*u gần 0; mu = 0 là giới hạn
    dấu(x) * u.
    """
    x = np.asarray(x, dtype=np.float64)
    u = np.log1p(np.abs(x))
    ra = np.empty_like(u)
    for chon, mu, dau in ((x >= 0, lam, 1.0), (x < 0, 2.0 - lam, -1.0)):
        ra[chon] = dau * (u[chon] if mu == 0 else np.expm1(mu * u[chon]) / mu)
    return ra


def log_hop_ly(lam, x):
    """Log-likelihood của lambda, bỏ hằng số: -(n/2) ln Var(T) + (lam - 1) * tổng dấu(x) ln(1+|x|).

    Số hạng thứ hai là ln của Jacobian. Trả về -inf khi phương sai bằng 0 hoặc không hữu hạn,
    để bộ tối ưu không chọn lambda làm mất hết thông tin.
    """
    with np.errstate(over="ignore", invalid="ignore"):
        ps = np.var(yeo_johnson(x, lam))
    if not (np.isfinite(ps) and ps > 0):
        return -np.inf
    return -0.5 * len(x) * np.log(ps) + (lam - 1) * np.sum(np.sign(x) * np.log1p(np.abs(x)))


def khoang_lambda(x):
    """Khoảng tìm lambda sao cho mọi số mũ trên phần học không vượt MU_TOI_DA về độ lớn.

    x >= 0 cần |lam| * u <= MU_TOI_DA; x < 0 cần |2 - lam| * u <= MU_TOI_DA, với u = ln(1+|x|).
    Khoảng chỉ có thể rỗng khi |x| trên e^300, lúc đó báo lỗi.
    """
    duoi, tren = -np.inf, np.inf
    for phan, tam in ((x[x > 0], 0.0), (-x[x < 0], 2.0)):
        if phan.size:
            ban_kinh = MU_TOI_DA / np.log1p(phan.max())
            duoi, tren = max(duoi, tam - ban_kinh), min(tren, tam + ban_kinh)
    if duoi >= tren:
        raise ValueError("Giá trị quá lớn cho Yeo-Johnson ở float64")
    return duoi, tren


def tim_lambda(x):
    """Lambda cực đại hóa log_hop_ly, bằng Brent có chặn của scipy. Trả về (lambda, số lần gọi hàm).

    Biến hằng: likelihood không xác định, quy ước lambda = 1 (phép đồng nhất), như scikit-learn.
    Không hội tụ hoặc nghiệm sát biên thì báo lỗi, không trả về lambda đáng ngờ.
    """
    x = np.asarray(x, dtype=np.float64)
    if not np.isfinite(x).all():
        raise ValueError("Yeo-Johnson chỉ nhận giá trị hữu hạn")
    if la_hang(x):
        return 1.0, 0
    duoi, tren = khoang_lambda(x)
    kq = minimize_scalar(lambda lam: -log_hop_ly(lam, x), bounds=(duoi, tren), method="bounded",
                         options={"xatol": XATOL_LAMBDA, "maxiter": SO_LAP_TOI_DA})
    sat_bien = min(kq.x - duoi, tren - kq.x) < 1e-3 * (tren - duoi)
    if not kq.success or not np.isfinite(kq.fun) or sat_bien:
        raise RuntimeError(f"Không tìm được lambda: {kq.x} trong [{duoi}, {tren}], {kq.message}")
    return float(kq.x), int(kq.nfev)


# ---------- Bộ biến đổi ----------
class ChuanHoa:
    """z = (x - trung bình) / độ lệch chuẩn (chia cho n), từng cột.

    Biến hằng trên phần học: chỉ trừ trung bình, chia cho 1. Tên các biến này nằm trong hang_.
    """

    def fit(self, X):
        self.trung_binh_ = X.mean()
        self.hang_ = [c for c in X if la_hang(X[c].to_numpy(dtype=np.float64))]
        self.do_lech_chuan_ = X.std(ddof=0)
        self.do_lech_chuan_[self.hang_] = 1.0
        return self

    def transform(self, X):
        return (X - self.trung_binh_) / self.do_lech_chuan_


class YeoJohnson:
    """Yeo-Johnson từng cột, lambda học bằng tim_lambda. Không kèm chuẩn hóa."""

    def fit(self, X):
        kq = {c: tim_lambda(X[c].to_numpy(dtype=np.float64)) for c in X}
        self.lambda_ = pd.Series({c: k[0] for c, k in kq.items()})
        self.so_lan_goi_ = pd.Series({c: k[1] for c, k in kq.items()})
        return self

    def transform(self, X):
        with np.errstate(over="ignore"):
            ra = pd.DataFrame({c: yeo_johnson(X[c].to_numpy(dtype=np.float64), self.lambda_[c])
                               for c in self.lambda_.index}, index=X.index)
        # Giá trị kiểm định vượt xa miền đã học có thể tràn số; phải báo chứ không trả về inf
        tran = ra.columns[~np.isfinite(ra).all()].tolist()
        if tran:
            raise OverflowError(f"Yeo-Johnson cho giá trị không hữu hạn ở biến: {tran}")
        return ra


class TienXuLySo:
    """Tiền xử lý của các cấu hình Gaussian; chỉ đổi các cột trong BIEN_SO, giữ thứ tự cột.

    kieu: "goc" (M1), "chuan_hoa" (M1b), "log1p" (M2: Log1p 14 biến rồi chuẩn hóa mọi biến số),
    "yeo_johnson" (M3: Yeo-Johnson rồi chuẩn hóa mọi biến số).
    """

    KIEU = ("goc", "chuan_hoa", "log1p", "yeo_johnson")

    def __init__(self, kieu):
        if kieu not in self.KIEU:
            raise ValueError(f"kieu phải là một trong {self.KIEU}")
        self.kieu = kieu

    def _bien_doi(self, X):
        """Phần trước chuẩn hóa."""
        so = X[self.cot_so_]
        if self.kieu == "log1p":
            log = [c for c in BIEN_LOG1P if c in so]
            so = so.assign(**log1p_khong_am(so[log]))
        elif self.kieu == "yeo_johnson":
            so = self.yeo_johnson_.transform(so)
        return so

    def fit(self, X):
        self.cot_so_ = [c for c in X if c in BIEN_SO]
        la = [c for c in X if c not in BIEN_SO and not X[c].isin([0, 1]).all()]
        if la:
            raise ValueError(f"Biến không phải biến số cũng không phải 0/1: {la}")
        if self.kieu == "yeo_johnson":
            self.yeo_johnson_ = YeoJohnson().fit(X[self.cot_so_])
        if self.kieu != "goc":
            self.chuan_hoa_ = ChuanHoa().fit(self._bien_doi(X))
        return self

    def transform(self, X):
        if self.kieu == "goc":
            return X.copy()
        return X.assign(**self.chuan_hoa_.transform(self._bien_doi(X)))

    def fit_transform(self, X):
        return self.fit(X).transform(X)


# ---------- Bảng cho báo cáo ----------
def bang_do_lech(X, y):
    """Độ lệch 44 biến số trong từng lớp: dữ liệu gốc, sau Log1p, sau Yeo-Johnson.

    Bảng mô tả, fit trên toàn bộ train. Khi đánh giá mô hình thì fit lại trong từng fold.
    """
    b = pd.DataFrame(index=pd.Index(BIEN_SO, name="bien"))
    for kieu in ("goc", "log1p", "yeo_johnson"):
        Z = TienXuLySo(kieu).fit_transform(X)[BIEN_SO]
        b[f"{kieu}_chung"] = Z.skew()
        for lop, ten in ((0, "unpopular"), (1, "popular")):
            b[f"{kieu}_{ten}"] = Z[y == lop].skew()
    return b.round(4).reset_index()


def bang_lambda(X, cac_fold):
    """Lambda học trên cả train và trên phần học của từng fold, đối chiếu PowerTransformer."""
    from sklearn.preprocessing import PowerTransformer

    so = X[BIEN_SO]
    yj, pt = YeoJohnson().fit(so), PowerTransformer(standardize=False).fit(so)
    b = pd.DataFrame({"lambda_train": yj.lambda_, "so_lan_goi_ham": yj.so_lan_goi_})
    for k, (hoc, _) in enumerate(cac_fold):
        b[f"lambda_fold_{k + 1}"] = YeoJohnson().fit(so.iloc[hoc]).lambda_
    b["lech_lambda_sklearn"] = (yj.lambda_ - pt.lambdas_).abs().map("{:.0e}".format)
    # So sau chuẩn hóa để mọi biến cùng thang đo
    ta = TienXuLySo("yeo_johnson").fit_transform(so)
    sk = PowerTransformer().fit_transform(so)
    b["lech_gia_tri_sklearn"] = (ta - sk).abs().max().map("{:.0e}".format)
    b["lambda_lon"] = (yj.lambda_.abs() > NGUONG_LAMBDA_LON).astype(int)
    return b.round(4).rename_axis("bien").reset_index()


def tom_tat(do_lech):
    """Số biến có |độ lệch| > 1 và trung vị |độ lệch| của 44 biến số, theo từng phép biến đổi."""
    d = do_lech.set_index("bien").abs()
    return pd.DataFrame({"so_bien_tren_1": (d > 1).sum(), "trung_vi": d.median().round(4),
                         "lon_nhat": d.max()}).rename_axis("phep_va_lop").reset_index()


def bang_ket_qua(X, y, cac_fold):
    """{tên file: bảng}, mọi số liệu của report/05."""
    lech = bang_do_lech(X, y)
    return {"do_lech.csv": lech, "tom_tat_do_lech.csv": tom_tat(lech),
            "lambda.csv": bang_lambda(X, cac_fold)}


def main():
    THU_MUC_KET_QUA.mkdir(parents=True, exist_ok=True)
    for ten, bang in bang_ket_qua(*doc_phan("train"), doc_fold()).items():
        ghi_csv(bang, THU_MUC_KET_QUA / ten)
        print(f"--- {ten}\n{bang.to_string(index=False)}")


if __name__ == "__main__":
    main()
