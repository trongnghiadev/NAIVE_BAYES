"""Thí nghiệm mở rộng: N4, N3, M10c, E2, E1 (đề cương 5.2).

N4: trường hợp biên của Log-Sum-Exp. N3: bốn cách cộng, trên dữ liệu tổng hợp và điểm log thật. M10c: isotonic,
hoàn thành thiết kế 2 x 4 của ngày 15. E2: PCA rồi Gaussian NB. E1: rời rạc hóa MDLP.
Mọi mô hình đánh giá bằng 5 fold đã khóa; không mô hình nào ở đây vào danh sách ứng viên của mô hình cuối.

Chạy: docker compose run --rm lab python src/run_extensions.py
(sau run_gaussian.py, run_categorical.py và run_calibration.py vì ghép với bảng của chúng)
Sinh: results/mo_rong/ (chỉ dùng train; N4 và một phần N3 dùng dữ liệu tổng hợp)
"""

from functools import partial

import mpmath
import numpy as np
import pandas as pd
from scipy.special import logsumexp

from calibration import CHAN_ISOTONIC, MoHinhHieuChinh
from categorical_nb import QuyTrinhPhanLoai
from data import GOC_REPO, ghi_csv
from eda import CHU, MAU, plt, so_vn
from evaluation import QuyTrinh, chay_cv, doc_train_cv, gop, hieu_theo_fold
from mdlp import QuyTrinhMDLP
from naive_bayes import GaussianNB
from numerical import CHU_SO_MPMATH, KIEU_SO, log_softmax, log_sum_exp
from pca import PCA
from run_calibration import chinh_alpha
from run_gaussian import tao as tao_gaussian
from run_optimization import luu_hinh
from run_stability import ThuaSo
from split import SEED
from summation import CACH_CONG, sai_so

THU_MUC_KET_QUA = GOC_REPO / "results" / "mo_rong"
COT = ["log_loss", "brier", "ece", "macro_f1", "roc_auc"]
CAC_N, SO_DAY = (58, 1_000, 10_000, 100_000), 20
TY_LE_PCA = (0.80, 0.90, 0.95)


# ---------- N4 ----------
def truong_hop_n4():
    """{tên: một hàng điểm log}."""
    inf = np.inf
    return {"Hai điểm bằng 0": [0, 0], "Rất âm: -1000, -1000": [-1000, -1000], "Rất dương: 1000, 1000": [1000, 1000],
            "Chênh lớn: 0, -1000": [0, -1000], "Chênh vừa: 0, -40": [0, -40], "Một điểm -inf": [-inf, -3],
            "Mọi điểm -inf": [-inf, -inf], "Một lớp duy nhất": [-7.5], "Ba lớp: -1000, -1001, -1002": [-1000, -1001, -1002],
            "Một triệu điểm bằng -20": [-20.0] * 1_000_000, "Gần giới hạn float32: 3e38, -3e38": [3e38, -3e38]}


def tham_chieu_lse(s):
    """LSE bằng mpmath; None biểu diễn log(0)."""
    with mpmath.workdps(CHU_SO_MPMATH):
        huu_han = [v for v in s if v != -np.inf]
        if not huu_han:
            return None
        m = mpmath.mpf(max(huu_han))
        # Các điểm giống nhau được gộp để trường hợp một triệu điểm không phải gọi exp một triệu lần
        gia_tri, so = np.unique(huu_han, return_counts=True)
        return m + mpmath.log(mpmath.fsum(int(k) * mpmath.exp(mpmath.mpf(float(v)) - m) for v, k in zip(gia_tri, so)))


def bang_n4():
    """So ba cách tính với mpmath ở hai kiểu số. Cột lech_* là sai lệch tuyệt đối."""
    dong = []
    for ten, s in truong_hop_n4().items():
        for kieu in KIEU_SO:
            x = np.array([s], dtype=kieu)
            dung = tham_chieu_lse(x[0].tolist())
            with np.errstate(all="ignore"):
                kq = {"truc_tiep": np.log(np.exp(x).sum(axis=1))[0], "lse": log_sum_exp(x)[0],
                      "scipy": logsumexp(x, axis=1)[0]}
                try:
                    lp = log_softmax(x)[0]
                    xac_suat = f"tổng = {np.exp(lp).sum():.6g}"
                except ValueError:
                    xac_suat = "ValueError"
            d = {"truong_hop": ten, "kieu": np.dtype(kieu).name, "tham_chieu": -np.inf if dung is None else float(dung)}
            for cach, v in kq.items():
                d[cach] = float(v)
                if dung is None:
                    d[f"lech_{cach}"] = 0.0 if np.isneginf(v) else np.inf
                else:
                    d[f"lech_{cach}"] = float(abs(mpmath.mpf(float(v)) - dung)) if np.isfinite(v) else np.inf
            dong.append(d | {"log_softmax": xac_suat})
    return pd.DataFrame(dong)


# ---------- N3 ----------
def day_tong_hop(loai, n, g):
    """SO_DAY dãy n số ở float64.

    cung_dau: log xác suất giả lập, đều trong [-5; 0]. khu_lon: các cặp +a, -a cỡ 10^4 xáo trộn cùng các số
    cỡ 1, nên tổng nhỏ hơn nhiều so với tổng trị tuyệt đối. lon_truoc: 10^8 đứng đầu, sau đó là các số trong [0; 1].
    """
    if loai == "cung_dau":
        return g.uniform(-5, 0, (SO_DAY, n))
    if loai == "lon_truoc":
        x = g.random((SO_DAY, n))
        x[:, 0] = 1e8
        return x
    a = g.normal(0, 1e4, (SO_DAY, n // 3))
    return g.permuted(np.concatenate([a, -a, g.random((SO_DAY, n - 2 * a.shape[1]))], axis=1), axis=1)


def bang_n3_tong_hop():
    """Sai số tương đối so với tổng đúng của chính dãy sau khi ép về kiểu đang xét."""
    g, dong = np.random.default_rng(SEED), []
    for loai in ("cung_dau", "khu_lon", "lon_truoc"):
        for n in CAC_N:
            goc = day_tong_hop(loai, n, g)
            for kieu in KIEU_SO:
                x = goc.astype(kieu)
                dieu_kien = np.median(np.abs(x.astype(np.float64)).sum(axis=1) / np.abs(CACH_CONG["fsum"](x.astype(np.float64))))
                for ten, cong in CACH_CONG.items():
                    td, chuan = sai_so(x, cong(x))
                    dong.append({"loai_day": loai, "n": n, "kieu": np.dtype(kieu).name, "cach": ten,
                                 "so_dieu_kien": dieu_kien, "sai_so_tuong_doi_trung_vi": np.median(td),
                                 "sai_so_tuong_doi_lon_nhat": td.max(),
                                 "sai_so_theo_u": np.median(chuan) / (np.finfo(kieu).eps / 2)})
    return pd.DataFrame(dong)


def bang_n3_that(X, y, cac_fold):
    """Cộng log-prior và 58 log thừa số của các bài kiểm định fold 1 bằng bốn cách; hậu quả lên P(Popular) và nhãn."""
    hoc, kd = cac_fold[0]
    dong = []
    for ma, tao in (("M3", partial(tao_gaussian, "M3")), ("M6_10", partial(QuyTrinhPhanLoai, "equal_frequency", 10))):
        t = ThuaSo(tao().fit(X.iloc[hoc], y.iloc[hoc]), X.iloc[kd], y.iloc[hoc])
        so_hang = np.concatenate([np.tile(np.log(t.tien_nghiem), (len(kd), 1, 1)), t.log_f], axis=1)
        for kieu in KIEU_SO:
            x = [so_hang[:, :, c].astype(kieu) for c in (0, 1)]
            # fsum của các số hạng đã ép kiểu, giữ ở float64: sai số chỉ còn cỡ 1e-16, dùng làm mốc cho P và nhãn
            goc = log_softmax(np.column_stack([CACH_CONG["fsum"](v.astype(np.float64)) for v in x]))
            for ten, cong in CACH_CONG.items():
                s = np.column_stack([cong(v) for v in x])
                assert s.dtype == kieu
                lp = log_softmax(s)
                td = np.concatenate([sai_so(v, s[:, c])[0] for c, v in enumerate(x)])
                dong.append({"mo_hinh": ma, "kieu": np.dtype(kieu).name, "cach": ten,
                             "sai_so_tuong_doi_trung_vi": np.median(td), "sai_so_tuong_doi_lon_nhat": td.max(),
                             "lech_p_lon_nhat": np.abs(np.exp(lp[:, 1].astype(np.float64)) - np.exp(goc[:, 1])).max(),
                             "so_nhan_khac": int(((lp[:, 1] >= lp[:, 0]) != (goc[:, 1] >= goc[:, 0])).sum())})
    return pd.DataFrame(dong)


# ---------- M10c, E1, E2 ----------
def cau_hinh():
    """{mã: hàm tạo}. M10c và E1 kèm bản 10 khoảng hoặc bản có hiệu chỉnh; đối chứng chạy lại để so cùng bảng."""
    ef = lambda b: partial(QuyTrinhPhanLoai, "equal_frequency", b)  # noqa: E731
    hc = lambda tao, cach="temperature", chinh=None: (lambda: MoHinhHieuChinh(tao, cach, chinh))  # noqa: E731
    ra = {"M10c": hc(ef(3), "isotonic"), "M7_long_Isotonic": hc(ef(3), "isotonic", chinh_alpha(3)),
          "M10c_10": hc(ef(10), "isotonic"), "M7_long_Isotonic_10": hc(ef(10), "isotonic", chinh_alpha(10)),
          "M6_3": ef(3), "M6_10": ef(10), "M10": hc(ef(3)), "M10_10": hc(ef(10)),
          "E1": QuyTrinhMDLP, "E1_T": hc(QuyTrinhMDLP), "M1b": partial(tao_gaussian, "M1b"), "M3": partial(tao_gaussian, "M3")}
    for kieu, hau in (("chuan_hoa", ""), ("yeo_johnson", "_YJ")):
        for r in TY_LE_PCA:
            ra[f"E2{hau}_{r * 100:.0f}"] = lambda r=r, k=kieu: QuyTrinh(PCA(r, k), GaussianNB())
    return ra


CAP = [("M10", "M10c"), ("M10_10", "M10c_10"), ("M6_3", "E1"), ("M6_10", "E1"), ("M10_10", "E1_T")] + [
    ("M1b", f"E2_{r * 100:.0f}") for r in TY_LE_PCA] + [("M3", f"E2_YJ_{r * 100:.0f}") for r in TY_LE_PCA]


def bang_2x4(kq):
    """Ghép isotonic vào thiết kế alpha x hiệu chỉnh của ngày 15."""
    b = pd.read_csv(GOC_REPO / "results" / "hieu_chinh" / "thiet_ke_alpha_hieu_chinh.csv").dropna(subset="so_khoang")
    dong = [{"cau_hinh": ma, "so_khoang": k, "alpha": a, "hieu_chinh": "isotonic"} | kq[ma].chi_so.mean()[
        ["log_loss", "brier", "ece", "macro_f1", "accuracy", "roc_auc"]].to_dict()
        for ma, k, a in (("M10c", 3, "mặc định"), ("M7_long_Isotonic", 3, "tối ưu"),
                         ("M10c_10", 10, "mặc định"), ("M7_long_Isotonic_10", 10, "tối ưu"))]
    thu_tu = {"khong": 0, "temperature": 1, "platt": 2, "isotonic": 3}
    return pd.concat([b, pd.DataFrame(dong)]).astype({"so_khoang": int}).sort_values(
        ["so_khoang", "alpha", "hieu_chinh"], key=lambda c: c.map(thu_tu) if c.name == "hieu_chinh" else c, kind="stable")


def bang_muc_chan(kq):
    """Bài bị isotonic gán xác suất ở mức chặn 1e-6 mà đoán sai: số bài và phần đóng góp vào Log Loss gộp."""
    dong = []
    for ma in ("M10c", "M7_long_Isotonic", "M10c_10", "M7_long_Isotonic_10"):
        d = kq[ma].du_doan
        mat = np.logaddexp(0, d["log_odds"]) - d["y"] * d["log_odds"]  # -log P(lớp đúng)
        cham = mat > -np.log(CHAN_ISOTONIC) * (1 - 1e-6)
        dong.append({"cau_hinh": ma, "so_bai_sai_o_muc_chan": int(cham.sum()),
                     "dong_gop_log_loss": mat[cham].sum() / len(d), "log_loss_bo_cac_bai_do": mat[~cham].mean()})
    return pd.DataFrame(dong)


def bang_mdlp(kq):
    """Mỗi fold: tổng K_i của 44 biến số, số biến không có điểm cắt nào, K lớn nhất."""
    dong = []
    for i, m in enumerate(kq["E1"].mo_hinh, 1):
        k = m.roi_rac.k_[list(m.roi_rac.bien_)]
        dong.append({"fold": i, "tong_k_bien_so": int(k.sum()), "so_bien_mot_khoang": int((k == 1).sum()),
                     "k_trung_vi": k.median(), "k_lon_nhat": int(k.max()), "bien_mot_khoang": " ".join(k.index[k == 1])})
    return pd.DataFrame(dong)


def tuong_quan_trong_lop(Z, y):
    """Trung bình |r| giữa các cột khác nhau, tính riêng trong từng lớp rồi lấy trung bình hai lớp."""
    ra = []
    for c in (0, 1):
        V = np.asarray(Z, dtype=np.float64)[np.asarray(y) == c]
        R = np.corrcoef(V[:, V.std(axis=0) > 0], rowvar=False)
        ra.append(np.abs(R[np.triu_indices(len(R), 1)]).mean())
    return np.mean(ra)


def bang_pca(X, y, cac_fold, kq):
    """Số thành phần và tương quan trong lớp trước, sau PCA; trung bình 5 fold, tính trên phần học."""
    dong = []
    for ma, k in kq.items():
        if not ma.startswith("E2"):
            continue
        o = []
        for (hoc, _), m in zip(cac_fold, k.mo_hinh):
            p, H, yh = m.tien_xu_ly, X.iloc[hoc], y.iloc[hoc]
            o.append((p.so_thanh_phan_, tuong_quan_trong_lop(p.truoc_.transform(H), yh), tuong_quan_trong_lop(p.transform(H), yh)))
        o = np.array(o)
        dong.append({"cau_hinh": ma, "so_thanh_phan_min": int(o[:, 0].min()), "so_thanh_phan_max": int(o[:, 0].max()),
                     "tuong_quan_truoc": o[:, 1].mean(), "tuong_quan_sau": o[:, 2].mean()})
    return pd.DataFrame(dong)


# ---------- Hình ----------
TEN_DAY = {"cung_dau": "Log xác suất giả lập (cùng dấu)", "khu_lon": "Khử lớn (+a và −a)", "lon_truoc": "Một số rất lớn đứng đầu"}


def ve_n3(b):
    """Sai số tương đối trung vị theo n; mỗi cột một loại dãy, mỗi hàng một kiểu số."""
    kieu_ve = {"Tuần tự": (MAU[0], "s", "-"), "Cộng cặp": (MAU[1], "o", "-"), "Kahan": (CHU, "^", "--"), "fsum": ("#777777", "x", ":")}
    hinh, truc = plt.subplots(2, 3, figsize=(10.5, 5.6), layout="constrained", sharex=True, sharey="row")
    for hang, kieu in zip(truc, ("float32", "float64")):
        san = np.finfo(kieu).eps / 100
        for ax, (loai, ten) in zip(hang, TEN_DAY.items()):
            for cach, (mau, dau, net) in kieu_ve.items():
                c = b[(b["loai_day"] == loai) & (b["kieu"] == kieu) & (b["cach"] == cach)]
                ax.plot(c["n"], c["sai_so_tuong_doi_trung_vi"].clip(lower=san), net + dau, color=mau, markersize=5,
                        markerfacecolor="white", label=cach)
            ax.set(xscale="log", yscale="log", title=f"{ten}, {kieu}")
            ax.title.set_fontsize(9)
            ax.grid()
        hang[0].set_ylabel("Sai số tương đối (trung vị)")
    for ax in truc[1]:
        ax.set_xlabel("Số số hạng n")
        ax.set_xticks(CAC_N, [so_vn(n) for n in CAC_N])
        ax.minorticks_off()
    hinh.legend(*truc[0, 0].get_legend_handles_labels(), loc="outside upper center", ncols=4, frameon=False)
    return hinh


def main():
    X, y, cac_fold = doc_train_cv("N4, N3, M10c, E2, E1")
    n4, n3, n3_that = bang_n4(), bang_n3_tong_hop(), bang_n3_that(X, y, cac_fold)
    kq = {ma: chay_cv(X, y, cac_fold, tao) for ma, tao in cau_hinh().items()}
    b = gop(kq)
    THU_MUC_KET_QUA.mkdir(parents=True, exist_ok=True)
    mu = lambda c: [f"{v:.2e}" for v in c]  # noqa: E731  sai số cỡ 1e-17 không giữ được khi làm tròn 6 chữ số
    for bang in (n4, n3, n3_that):
        cot = [c for c in bang if c.startswith(("lech_", "sai_so_tuong_doi"))]
        bang[cot] = bang[cot].apply(mu)
    tb = b.groupby("cau_hinh", sort=False)[COT].mean().reset_index()
    ra = {"n4_truong_hop_bien.csv": n4, "n3_tong_hop.csv": n3, "n3_diem_log.csv": n3_that, "tong_hop.csv": tb,
          "chi_so_fold.csv": b, "hieu_theo_fold.csv": hieu_theo_fold(b, CAP), "hieu_chinh_2x4.csv": bang_2x4(kq),
          "isotonic_muc_chan.csv": bang_muc_chan(kq), "e1_so_khoang.csv": bang_mdlp(kq), "e2_pca.csv": bang_pca(X, y, cac_fold, kq)}
    for ten, bang in ra.items():
        ghi_csv(bang.round(6), THU_MUC_KET_QUA / ten)
        if "fold" not in ten:
            print(f"--- {ten}\n{bang.round(4).to_string(index=False)}")
    hinh_n3 = n3.astype({"sai_so_tuong_doi_trung_vi": float})
    luu_hinh(THU_MUC_KET_QUA, {"n3_sai_so": ve_n3(hinh_n3)})


if __name__ == "__main__":
    main()
