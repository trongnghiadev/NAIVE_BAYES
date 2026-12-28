"""Hiệu chỉnh xác suất (M10, M10b), thiết kế alpha x hiệu chỉnh, hàm mục tiêu thứ tư của O1 (đề cương 5.1).

Mọi cấu hình chạy trong 5 fold ngoài. T, A, B và alpha tối ưu đều được chọn bằng 5 fold bên trong
phần học, fold kiểm định ngoài không tham gia; vì vậy so sánh giữa chúng không bị thiên lệch chọn
tham số như M4, M7 của ngày 14.

Mã M7_long là "alpha tối ưu trong phần học": cùng mô hình với M7 nhưng alpha chọn lồng trong từng
fold ngoài. Hậu tố _10 là bản 10 khoảng, dùng làm đối chứng và để khớp số thăm dò.

Chạy: docker compose run --rm -e SO_CONTAINER_KHAC=0 lab python src/run_calibration.py
(sau run_optimization.py vì ghép với bảng O1 của nó; BO_DO_THOI_GIAN=1 để giữ các file thời gian đã có)
Sinh: results/hieu_chinh/ (chỉ dùng train)
"""

import warnings

import numpy as np
import pandas as pd
from scipy.stats import binomtest

from calibration import MIEN_LOG_T, MoHinhHieuChinh, log_odds, log_p_tu_log_odds
from categorical_nb import QuyTrinhPhanLoai
from data import GOC_REPO, ghi_csv
from eda import CHU, MAU, plt, so_vn
from evaluation import bang_tu_tin, chay_cv, chi_so, doc_train_cv, gop, hieu_theo_fold, luu_ket_qua
from optimization import TRONG_KHOANG, brent_co_chan
from run_gaussian import tao as tao_gaussian
from run_optimization import (DO_THOI_GIAN, MIEN, MucTieu, MucTieuAlpha, THU_MUC_KET_QUA as THU_MUC_O1,
                              cau_hinh_may, do_nhay, khao_sat, khong_luoi, luu_hinh, moc_nhieu_tang, so_sanh, tim,
                              ve_do_nhay, ve_khao_sat)

THU_MUC_KET_QUA = GOC_REPO / "results" / "hieu_chinh"
SO_KHOANG_RELIABILITY = 10
MIEN_PHONG_TO, BUOC_PHONG_TO = (0, 1.5), 0.05  # log10(T), vùng quanh đáy để vẽ rõ
LUU_DU_DOAN = ["M10", "M10b", "M7_long", "M10_10"]  # các cấu hình cần cho những ngày sau


class MucTieuNhietDo(MucTieu):
    """J(t) = trung bình Log Loss 5 fold của sigmoid(z / 10^t); z là dự đoán ngoài fold của mô hình nền.

    Cùng định nghĩa J với ba hàm mục tiêu của ngày 14, nên dùng để so phương pháp tối ưu. T của M10
    không lấy từ đây mà chọn bên trong phần học của từng fold.
    """

    def __init__(self, y, cac_fold, du_doan):
        super().__init__(y, cac_fold)
        z = du_doan["log_odds"].to_numpy()
        for f, (_, kd) in zip(self.fold, cac_fold):
            f["z"] = z[kd]

    def log_p(self, t):
        return [log_p_tu_log_odds(f["z"] / 10.0 ** t) for f in self.fold]


def chinh_alpha(so_khoang):
    """Hàm chọn alpha cho MoHinhHieuChinh: lưới thưa rồi Brent trên các fold bên trong phần học.

    Trạng thái tìm kiếm được giữ lại để ghi vào tham_so.csv; khác "cực tiểu trong khoảng" thì cảnh báo.
    """
    def chinh(X, y, cac_fold):
        J = MucTieuAlpha(X, y, cac_fold, "equal_frequency", so_khoang)
        k, (t, _, _), _ = tim(J, MIEN["alpha"], brent_co_chan)
        if k.trang_thai != TRONG_KHOANG:
            warnings.warn(f"Tìm alpha, {so_khoang} khoảng: {k.trang_thai}, log10(alpha) = {t:.3f}", RuntimeWarning,
                          stacklevel=2)
        ham = lambda: QuyTrinhPhanLoai("equal_frequency", so_khoang, 10 ** t)  # noqa: E731
        ham.log10_alpha, ham.trang_thai = t, k.trang_thai
        return ham
    return chinh


def cau_hinh():
    """{mã: (số khoảng hoặc None với M3, alpha, cách hiệu chỉnh, hàm tạo)}.

    Thêm isotonic: khai báo trong calibration.CACH rồi thêm vào CACH_HIEU_CHINH.
    """
    ra = {}
    for b, hau in ((3, ""), (10, "_10")):
        nen = lambda b=b: QuyTrinhPhanLoai("equal_frequency", b)  # noqa: E731
        for cach, ma_md, ma_tu in CACH_HIEU_CHINH:
            ra[ma_md.format(b=b, hau=hau)] = (b, "mặc định", cach, lambda nen=nen, c=cach: MoHinhHieuChinh(nen, c))
            ra[ma_tu.format(b=b, hau=hau)] = (b, "tối ưu", cach,
                                             lambda nen=nen, c=cach, b=b: MoHinhHieuChinh(nen, c, chinh_alpha(b)))
    m3 = lambda: tao_gaussian("M3")  # noqa: E731
    return ra | {"M3_T": (None, "–", "temperature", lambda: MoHinhHieuChinh(m3, "temperature")),
                 "M3_Platt": (None, "–", "platt", lambda: MoHinhHieuChinh(m3, "platt"))}


# (cách hiệu chỉnh, mã khi alpha mặc định, mã khi alpha tối ưu)
CACH_HIEU_CHINH = [("khong", "M6_{b}", "M7_long{hau}"), ("temperature", "M10{hau}", "M7_long_T{hau}"),
                   ("platt", "M10b{hau}", "M7_long_Platt{hau}")]
CAP = [(a + h, b + h) for h in ("", "_10") for a, b in (
    ("M7_long", "M10"), ("M10", "M10b"), ("M10", "M7_long_T"), ("M7_long", "M7_long_T"), ("M10b", "M7_long_Platt"))]
CAP = [("M6_3", "M10"), ("M6_3", "M10b"), ("M6_3", "M7_long"), ("M6_10", "M10_10"), ("M6_10", "M10b_10"),
       ("M6_10", "M7_long_10"), ("M10", "M10_10"), ("M3_T", "M3_Platt")] + CAP


# ---------- Bảng ----------
def bang_thiet_ke(ch, kq):
    """Thiết kế alpha x cách hiệu chỉnh: trung bình 5 fold ngoài."""
    dong = []
    for ma, (b, alpha, cach, _) in ch.items():
        tb = kq[ma].chi_so.mean()
        dong.append({"cau_hinh": ma, "so_khoang": b if b else "", "alpha": alpha, "hieu_chinh": cach} |
                    tb[["log_loss", "brier", "ece", "macro_f1", "accuracy", "roc_auc"]].to_dict())
    return pd.DataFrame(dong)


def bang_tham_so(kq):
    """T, A, B, alpha và chi phí ở từng fold ngoài."""
    dong = []
    for ma, k in kq.items():
        for i, m in enumerate(k.mo_hinh, 1):
            h = m.hieu_chinh_
            dong.append({"cau_hinh": ma, "fold": i, "log10_alpha": getattr(m.tao_, "log10_alpha", np.nan),
                         "trang_thai_alpha": getattr(m.tao_, "trang_thai", ""),
                         "T": getattr(h, "T_", np.nan), "so_lan_goi_brent": getattr(h, "so_lan_goi_", np.nan),
                         "A": getattr(h, "A_", np.nan), "B": getattr(h, "B_", np.nan),
                         "so_buoc_newton": getattr(h, "so_buoc_", np.nan)})
    b = pd.DataFrame(dong)
    return b[b[["log10_alpha", "T", "A"]].notna().any(axis=1)]


def bang_bat_bien(X, cac_fold, kq):
    """Temperature không đổi thứ hạng và nhãn: so log-odds trước và sau của CHÍNH mô hình đã học lại."""
    dong = []
    for ma, k in kq.items():
        if not hasattr(k.mo_hinh[0].hieu_chinh_, "T_"):
            continue
        doi, lech = 0, 0.0
        for (_, kd), m in zip(cac_fold, k.mo_hinh):
            y, z = k.du_doan["y"].to_numpy()[kd], log_odds(m.nen_, X.iloc[kd])
            a, b = chi_so(y, log_p_tu_log_odds(z)), chi_so(y, m.hieu_chinh_.log_xac_suat(z))
            doi += int(((z >= 0) != (z / m.hieu_chinh_.T_ >= 0)).sum())
            lech = max(lech, abs(a["roc_auc"] - b["roc_auc"]))
        dong.append({"cau_hinh": ma, "so_nhan_bi_doi": doi, "lech_roc_auc_lon_nhat": f"{lech:.1e}"})
    return pd.DataFrame(dong)


def bang_reliability(kq, so_khoang=SO_KHOANG_RELIABILITY):
    """Mỗi khoảng xác suất: số bài, xác suất trung bình, tỷ lệ Popular và khoảng tin cậy Wilson 95%."""
    dong = []
    for ma, k in kq.items():
        d = k.du_doan
        kh = np.minimum((d["p_popular"] * so_khoang).astype(int), so_khoang - 1)
        for j, g in d.groupby(kh):
            kt = binomtest(int(g["y"].sum()), len(g)).proportion_ci(method="wilson")
            dong.append({"cau_hinh": ma, "khoang": j + 1, "so_bai": len(g), "p_trung_binh": g["p_popular"].mean(),
                         "ty_le_popular": g["y"].mean(), "ktc95_duoi": kt.low, "ktc95_tren": kt.high})
    return pd.DataFrame(dong)


# ---------- Hình ----------
def ve_reliability(b, ten):
    """Biểu đồ reliability (hàng trên) và số bài mỗi khoảng (hàng dưới) của các cấu hình trong ten."""
    hinh, truc = plt.subplots(2, len(ten), figsize=(2.6 * len(ten), 4.2), layout="constrained", sharex=True,
                              sharey="row", height_ratios=[3, 1])
    for (tren, duoi), (ma, nhan) in zip(truc.T, ten.items()):
        c = b[b["cau_hinh"] == ma]
        tren.plot([0, 1], [0, 1], "--", color=CHU, linewidth=1, label="Hiệu chỉnh hoàn hảo")
        tren.errorbar(c["p_trung_binh"], c["ty_le_popular"],
                      [c["ty_le_popular"] - c["ktc95_duoi"], c["ktc95_tren"] - c["ty_le_popular"]], fmt="-o",
                      color=MAU[1], ecolor=CHU, elinewidth=1, capsize=2, markersize=5, label="Quan sát, khoảng tin cậy 95%")
        duoi.bar((c["khoang"] - 0.5) / SO_KHOANG_RELIABILITY, c["so_bai"], 0.09, color=MAU[1])
        tren.set_title(nhan, fontsize=9)
        duoi.set_xlabel("P(Popular) dự đoán")
        tren.set_aspect("equal")
        for a in (tren, duoi):
            a.set_xlim(0, 1)
            a.grid(axis="y")
            a.xaxis.set_major_formatter(lambda v, _: so_vn(v, 1))
        tren.set_ylim(0, 1)
        tren.yaxis.set_major_formatter(lambda v, _: so_vn(v, 1))
        duoi.yaxis.set_major_formatter(lambda v, _: so_vn(v))
    truc[0, 0].set_ylabel("Tỷ lệ Popular thực tế")
    truc[1, 0].set_ylabel("Số bài")
    hinh.legend(*truc[0, 0].get_legend_handles_labels(), loc="outside upper center", ncols=2, frameon=False)
    return hinh


def o1_nhiet_do(y, cac_fold, kq):
    """Hàm mục tiêu thứ tư của O1 trên nhánh chính (3 khoảng) và đối chứng (10 khoảng)."""
    ham = {"T_EF3": MucTieuNhietDo(y, cac_fold, kq["M6_3"].du_doan),
           "T_EF10": MucTieuNhietDo(y, cac_fold, kq["M6_10"].du_doan)}
    chay = lambda f, **kw: pd.concat([f(t, J, MIEN_LOG_T, **kw) for t, J in ham.items()], ignore_index=True)  # noqa: E731
    phong_to = pd.concat([khao_sat(t, J, MIEN_PHONG_TO, 0, BUOC_PHONG_TO) for t, J in ham.items()], ignore_index=True)
    return chay(so_sanh), chay(moc_nhieu_tang), chay(khao_sat, mo_rong=0), phong_to, chay(do_nhay), chay(khong_luoi)


def main():
    X, y, cac_fold = doc_train_cv("Hiệu chỉnh xác suất: M10, M10b")
    ch = cau_hinh()
    kq = {ma: chay_cv(X, y, cac_fold, tao) for ma, (*_, tao) in ch.items()}
    o1, tang, ks, phong_to, nhay, thang = o1_nhiet_do(y, cac_fold, kq)
    rel, bang = bang_reliability(kq), gop(kq)
    luu_ket_qua(THU_MUC_KET_QUA, kq, {
        "thiet_ke_alpha_hieu_chinh.csv": bang_thiet_ke(ch, kq), "tham_so.csv": bang_tham_so(kq),
        "hieu_theo_fold.csv": hieu_theo_fold(bang, CAP), "bat_bien_temperature.csv": bang_bat_bien(X, cac_fold, kq),
        "muc_tu_tin.csv": bang_tu_tin(kq), "reliability.csv": rel, "o1_nhiet_do.csv": o1.drop(columns="giay_trung_vi"),
        "o1_nhiet_do_luoi_nhieu_tang.csv": tang, "o1_nhiet_do_khao_sat.csv": ks,
        "o1_nhiet_do_phong_to.csv": phong_to, "o1_nhiet_do_khong_luoi.csv": thang}, luu_du_doan=LUU_DU_DOAN)
    ngay_14 = [pd.read_csv(THU_MUC_O1 / f"{ten}.csv") for ten in ("o1_so_sanh", "o1_luoi_nhieu_tang")]
    ghi_csv(pd.concat([*ngay_14, o1.drop(columns="giay_trung_vi"), tang]).round(6), THU_MUC_KET_QUA / "o1_day_du.csv")
    ghi_csv(nhay.assign(sai_lech_log_loss=nhay["sai_lech_log_loss"].map("{:.1e}".format)).round(6),
            THU_MUC_KET_QUA / "o1_nhiet_do_do_nhay.csv")
    if DO_THOI_GIAN:
        ghi_csv(o1[["ham_muc_tieu", "phuong_phap", "tong_so_lan_goi", "giay_trung_vi"]],
                THU_MUC_KET_QUA / "o1_nhiet_do_thoi_gian.csv")
        ghi_csv(cau_hinh_may(), THU_MUC_KET_QUA / "o1_cau_hinh_may.csv")
    print(nhay.to_string(), o1[["ham_muc_tieu", "phuong_phap", "giay_trung_vi"]].to_string(), sep="\n")
    luu_hinh(THU_MUC_KET_QUA, {
        "reliability": ve_reliability(rel, {"M6_3": "M6 (không hiệu chỉnh)", "M7_long": "alpha tối ưu trong phần học",
                                            "M10": "M10: Temperature", "M10b": "M10b: Platt"}),
        "o1_nhiet_do_khao_sat": ve_khao_sat(ks, o1, phong_to), "o1_nhiet_do_do_nhay": ve_do_nhay(nhay)})


if __name__ == "__main__":
    main()
