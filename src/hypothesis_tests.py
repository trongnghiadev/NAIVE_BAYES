"""So sánh hai mô hình trên cùng tập bài: hoán vị theo cặp, bootstrap theo cặp, Holm (đề cương 5.5).

Giả thuyết không của kiểm định hoán vị: dự đoán của hai mô hình trên mỗi bài hoán đổi được cho nhau. Khi đó
đổi chỗ ngẫu nhiên từng cặp dự đoán không làm đổi phân phối của hiệu chỉ số. Mọi kiểm định là hai phía và
    p = (1 + số lần |hiệu sau hoán vị| >= |hiệu quan sát|) / (B + 1),
nên p không bao giờ bằng 0, và bằng 1 khi hai mô hình giống hệt nhau.

Bootstrap lấy lại mẫu theo khối: mỗi khối là một bài (giao thức ngẫu nhiên) hoặc một ngày đăng (giao thức
thời gian). Khoảng tin cậy là khoảng phân vị, không hiệu chỉnh Holm.

Chạy: docker compose run --rm lab python src/hypothesis_tests.py
Sinh: results/chay_kho/mo_phong_loai_1.csv (mô phỏng mức sai loại I, dữ liệu tổng hợp)
"""

import numpy as np
import pandas as pd

from data import GOC_REPO, ghi_csv
from split import SEED

SAI_SO_TUONG_DOI = 1e-12  # hai hiệu lệch nhau dưới mức này là do làm tròn, coi là bằng
SO_LAN_MOI_LO = 500
CHI_SO_CO_KIEM_DINH = ("macro_f1", "log_loss")
CHI_SO_BOOTSTRAP = ("macro_f1", "accuracy", "log_loss", "brier")


def _p_gia_tri(hieu, quan_sat):
    nguong = abs(quan_sat) - SAI_SO_TUONG_DOI * max(1.0, abs(quan_sat))
    return (1 + int((np.abs(hieu) >= nguong).sum())) / (len(hieu) + 1)


# ---------- Hoán vị ----------
def hoan_vi_trung_binh(a, b, so_lan, rng):
    """(hiệu trung bình b - a, p) cho chỉ số là trung bình trên từng bài, ví dụ Log Loss.

    Đổi chỗ hai mô hình ở một bài chỉ đổi dấu của d = b - a ở bài đó, nên mỗi lần hoán vị là một dãy dấu
    ngẫu nhiên. Bài có d = 0 không ảnh hưởng và được bỏ khỏi phép nhân.
    """
    d = np.asarray(b, dtype=np.float64) - np.asarray(a, dtype=np.float64)
    if not np.isfinite(d).all():
        raise ValueError("Mất mát từng bài phải hữu hạn")
    n, khac = len(d), d[d != 0]
    hieu = np.concatenate([(rng.integers(0, 2, (min(SO_LAN_MOI_LO, so_lan - i), len(khac)), dtype=np.int8) * 2.0 - 1) @ khac
                           for i in range(0, so_lan, SO_LAN_MOI_LO)]) / n
    return d.sum() / n, _p_gia_tri(hieu, d.sum() / n)


def macro_f1_tu_dem(tp, fp, so_1, so_0):
    """Macro-F1 từ TP, FP (số hoặc mảng) khi có so_1 bài Popular và so_0 bài Unpopular."""
    fn, tn = so_1 - tp, so_0 - fp
    f = [2 * k / np.maximum(2 * k + fp + fn, 1) for k in (tp, tn)]
    return (f[0] + f[1]) / 2


def hoan_vi_macro_f1(y, nhan_a, nhan_b, so_lan, rng):
    """(hiệu Macro-F1 b - a, p).

    Macro-F1 chỉ phụ thuộc số lần đoán 1 trong mỗi lớp thật. Bài mà hai mô hình đoán giống nhau thì đổi chỗ
    không đổi gì. Ở m bài đoán khác nhau của một lớp thật, đổi chỗ với xác suất 1/2 nghĩa là số lần a đoán 1
    sau hoán vị theo phân phối nhị thức B(m, 1/2), còn b nhận phần còn lại. Vì vậy chỉ cần sinh hai số nhị
    thức cho mỗi lần hoán vị; phân phối trùng khớp với cách đổi chỗ từng bài.
    """
    y, a, b = (np.asarray(v).astype(int) for v in (y, nhan_a, nhan_b))
    n1, n0 = int((y == 1).sum()), int((y == 0).sum())
    chung, khac, cua_a = [], [], []
    for c in (1, 0):
        t = y == c
        chung.append(int((t & (a == 1) & (b == 1)).sum()))
        khac.append(int((t & (a != b)).sum()))
        cua_a.append(int((t & (a == 1) & (b == 0)).sum()))

    def hieu(x1, x0):
        return (macro_f1_tu_dem(chung[0] + khac[0] - x1, chung[1] + khac[1] - x0, n1, n0)
                - macro_f1_tu_dem(chung[0] + x1, chung[1] + x0, n1, n0))

    quan_sat = float(hieu(*cua_a))
    return quan_sat, _p_gia_tri(hieu(rng.binomial(khac[0], 0.5, so_lan), rng.binomial(khac[1], 0.5, so_lan)), quan_sat)


def holm(p):
    """p đã hiệu chỉnh Holm: xếp tăng dần, nhân p thứ i với (m - i + 1), giữ cho không giảm, chặn ở 1."""
    p = np.asarray(p, dtype=np.float64)
    thu_tu, m = np.argsort(p, kind="stable"), len(p)
    ra = np.empty(m)
    ra[thu_tu] = np.minimum(np.maximum.accumulate(p[thu_tu] * (m - np.arange(m))), 1)
    return ra


# ---------- Bootstrap ----------
def thanh_phan(y, nhan, log_p1, log_p0):
    """Mảng n x 7: tp, fp, fn, tn, mất mát log, mất mát Brier, 1. Mọi chỉ số bootstrap là hàm của tổng các cột."""
    y, nhan = np.asarray(y) == 1, np.asarray(nhan) == 1
    with np.errstate(under="ignore"):
        brier = (np.exp(log_p1) - y) ** 2
    return np.column_stack([y & nhan, ~y & nhan, y & ~nhan, ~y & ~nhan, -np.where(y, log_p1, log_p0), brier,
                            np.ones(len(y))]).astype(np.float64)


def chi_so_tu_tong(s):
    """{chỉ số: mảng} từ các tổng (..., 7)."""
    tp, fp, fn, tn, ll, br, n = np.moveaxis(np.asarray(s), -1, 0)
    return {"macro_f1": macro_f1_tu_dem(tp, fp, tp + fn, fp + tn), "accuracy": (tp + tn) / n, "log_loss": ll / n, "brier": br / n}


def trong_so_bootstrap(so_khoi, so_lan, rng):
    """so_lan x so_khoi: số lần mỗi khối được rút khi lấy so_khoi khối có hoàn lại."""
    return rng.multinomial(so_khoi, np.full(so_khoi, 1 / so_khoi), size=so_lan).astype(np.float64)


def bootstrap(cac_thanh_phan, so_lan, rng, khoi=None):
    """Danh sách {chỉ số: so_lan giá trị}, một phần tử cho mỗi mô hình, dùng CHUNG các lần rút (theo cặp).

    khoi: nhãn khối của từng bài, ví dụ ngày đăng; None nghĩa là mỗi bài một khối. Các bài cùng khối luôn được
    rút cùng nhau, nên tương quan trong ngày được giữ lại.
    """
    tong = cac_thanh_phan
    if khoi is not None:
        _, ma = np.unique(np.asarray(khoi), return_inverse=True)
        tong = [np.stack([np.bincount(ma, weights=c) for c in t.T], axis=1) for t in cac_thanh_phan]
    W = trong_so_bootstrap(len(tong[0]), so_lan, rng)
    return [chi_so_tu_tong(W @ t) for t in tong]


def khoang_tin_cay(v, muc=0.95):
    return tuple(float(q) for q in np.quantile(v, [(1 - muc) / 2, (1 + muc) / 2]))


# ---------- Mô phỏng ----------
def mo_phong_loai_1(so_tap, n, so_hoan_vi, muc, rng):
    """Tỷ lệ bác bỏ khi hai mô hình thật sự ngang nhau; phải gần muc.

    Mỗi tập: log-odds thật u, hai mô hình cùng thấy u nhưng có nhiễu độc lập cùng phân phối, nên hoán đổi
    được cho nhau. Trả về {chỉ số: tỷ lệ p <= muc}.
    """
    bac_bo = dict.fromkeys(CHI_SO_CO_KIEM_DINH, 0)
    for _ in range(so_tap):
        u = rng.normal(size=n)
        y = (rng.random(n) < 1 / (1 + np.exp(-u))).astype(int)
        za, zb = u + rng.normal(size=n), u + rng.normal(size=n)
        bac_bo["macro_f1"] += hoan_vi_macro_f1(y, za >= 0, zb >= 0, so_hoan_vi, rng)[1] <= muc
        mat = [np.logaddexp(0, z) - y * z for z in (za, zb)]
        bac_bo["log_loss"] += hoan_vi_trung_binh(*mat, so_hoan_vi, rng)[1] <= muc
    return {k: v / so_tap for k, v in bac_bo.items()}


def main(so_tap=2000, n=2000, so_hoan_vi=999, muc=0.05):
    """Ghi tỷ lệ bác bỏ kèm sai số chuẩn nhị thức của chính mô phỏng."""
    ty_le = mo_phong_loai_1(so_tap, n, so_hoan_vi, muc, np.random.default_rng(SEED))
    b = pd.DataFrame([{"chi_so": c, "so_tap": so_tap, "so_bai_moi_tap": n, "so_hoan_vi": so_hoan_vi, "muc_y_nghia": muc,
                       "ty_le_bac_bo": v, "sai_so_chuan": np.sqrt(muc * (1 - muc) / so_tap)} for c, v in ty_le.items()])
    ghi_csv(b.round(6), GOC_REPO / "results" / "chay_kho" / "mo_phong_loai_1.csv")
    print(b.to_string(index=False))


if __name__ == "__main__":
    main()
