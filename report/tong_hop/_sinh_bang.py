"""Sinh mọi bảng số của báo cáo cuối (``bang/*.tex``) từ CSV trong ``results/`` và ``configs/khoa.json``; kiểm số trong lời văn.

Chỉ đọc file đã ghi, không học và không chấm lại. Tiêu đề và nhãn của bảng nằm trong ``chuong/*.tex``.

Chạy từ gốc repo (hoặc trong container: docker compose run --rm lab python report/tong_hop/_sinh_bang.py ...):
    python report/tong_hop/_sinh_bang.py                ghi lại bang/*.tex
    python report/tong_hop/_sinh_bang.py --kiem         không ghi gì; mã thoát 1 nếu lệch
    python report/tong_hop/_sinh_bang.py --ghi-ma-bam   chạy ngay sau khi biên dịch và chép bao_cao.pdf vào đây

``--kiem`` làm sáu việc:
1. sinh lại bảng trong bộ nhớ và so nguyên văn với ``bang/``; báo file thừa, thiếu;
2. mỗi bảng được đúng một chương nạp;
3. mọi số thập phân (dấu phẩy) và số nguyên có dấu chấm trong lời văn phải có trong tập nguồn: số in trong các bảng, các số có
   tên ở ``so_loi_van`` (lấy thẳng từ CSV) và hằng số của giao thức hoặc công thức ở ``HANG_SO``;
4. số viết sát dấu + hoặc − phải có trong nguồn với đúng dấu đó;
5. danh mục tài liệu xếp đúng thứ tự trích dẫn đầu tiên, không thừa, không thiếu;
6. ``bao_cao.pdf`` được biên dịch từ đúng các file hiện tại, theo mã băm trong ``bao_cao.nguon.json``.
Phép kiểm số chỉ bảo đảm con số có thật trong nguồn, không bảo đảm câu văn dùng đúng ý. Số nguyên nhỏ hơn 1.000 không được kiểm.
"""
import hashlib
import json
import re
import sys
from decimal import ROUND_HALF_UP, Decimal
from functools import lru_cache
from pathlib import Path

import pandas as pd

DAY = Path(__file__).resolve().parent
GOC = DAY.parents[1]
KQ = GOC / "results"
TEN = {"M0": "M0: luôn đoán lớp đa số", "M0b": "M0b: xác suất cố định", "M1": "M1: Gaussian, dữ liệu gốc", "M1b": "M1b: Gaussian, chuẩn hóa",
       "M2": "M2: Gaussian, Log1p", "M3": "M3: Gaussian, Yeo-Johnson", "M4": "M4: M3 tối ưu $s$", "M5": "M5: Categorical, chia đều độ rộng",
       "M6": "M6: Categorical, 3 khoảng", "M6_10": "M6: Categorical, 10 khoảng", "M7": "M7: 3 khoảng, tối ưu $\\alpha$", "M7_10": "M7: 10 khoảng, tối ưu $\\alpha$",
       "M8": "M8: M7 với 30 biến", "M9": "\\textbf{M9: mô hình cuối}", "M9_05": "M9 ở ngưỡng 0,5", "M10": "M10: 3 khoảng, Temperature", "M10b": "M10b: 3 khoảng, Platt",
       "M10c": "M10c: 3 khoảng, isotonic", "M10b_10": "M10b: 10 khoảng, Platt", "M10c_10": "M10c: 10 khoảng, isotonic", "M11": "M11: Mixed NB", "M12": "M12: Logistic Regression", "M13": "M13: Random Forest"}


# ---------------------------------------------------------------- định dạng và đọc file
def so(x, n=3, dau=False):
    """``x`` với ``n`` chữ số thập phân, nửa làm tròn ra xa 0, dấu phẩy thập phân."""
    if pd.isna(x):
        return "–"
    x = Decimal(repr(float(x))).quantize(Decimal(1).scaleb(-n), rounding=ROUND_HALF_UP)
    s = f"{abs(x):f}".replace(".", ",")
    return s if x == 0 else ("+" if dau and x > 0 else "−" if x < 0 else "") + s


def pt(x, n=1):
    return so(100 * x, n)


def ng(x):
    return f"{int(x):,}".replace(",", ".")


def mu(x):
    """5,9·10^{-15} trong chế độ toán."""
    if pd.isna(x):
        return "–"
    a, b = f"{float(x):.1e}".split("e")
    return f"${a.replace('.', '{,}')}\\cdot10^{{{int(b)}}}$"


def ktc(a, b, n=3):
    return f"[{so(a, n)}; {so(b, n)}]"


@lru_cache(None)
def doc(f, khoa=None):
    b = pd.read_csv(KQ / f)
    return b.set_index(khoa) if khoa else b


def o(f, khoa, hang, cot):
    """Một ô của CSV."""
    return doc(f, khoa).loc[hang, cot]


def tim(f, **loc):
    """Các dòng thỏa mọi điều kiện cột = giá trị; phải có ít nhất một."""
    b = doc(f)
    for k, v in loc.items():
        b = b[b[k] == v]
    assert len(b), (f, loc)
    return b


def mot(f, cot, **loc):
    b = tim(f, **loc)
    assert len(b) == 1, (f, loc, len(b))
    return b.iloc[0][cot]


def th(f, m, c, cot="trung_binh"):
    """Giá trị trong file ``tong_hop`` dạng dài."""
    return mot(f, cot, cau_hinh=m, chi_so=c)


def hai(a, b):
    """Tiêu đề cột hai dòng."""
    return f"\\shortstack[r]{{{a}\\\\{b}}}"


def khoa_json():
    return json.loads((GOC / "configs/khoa.json").read_text(encoding="utf8"))


def bang(can, dau, dong, ngat=()):
    ra = [f"\\begin{{tabular}}{{{can}}}", "\\toprule", " & ".join(dau) + " \\\\", "\\midrule"]
    for i, d in enumerate(dong):
        if i in ngat:
            ra.append("\\midrule")
        ra.append(" & ".join(d) + " \\\\")
    return "\n".join(ra + ["\\bottomrule", "\\end{tabular}"]) + "\n"


# ---------------------------------------------------------------- dữ liệu, tiền xử lý
def b_chia():
    t = doc("chia_du_lieu/thong_ke.csv", "chi_tieu")["gia_tri"]
    test_pop = mot("kiem_thu/test/chi_so.csv", "ty_le_popular", mo_hinh="M9")
    return bang("llrr", ["Cách chia", "Phần", "Số bài", "Popular (\\%)"],
                [["Ngẫu nhiên, phân tầng 80/20", "Huấn luyện (5 fold)", ng(t["so_bai_train"]), pt(t["ty_le_popular_train"], 2)],
                 ["", "Kiểm tra", ng(t["so_bai_test"]), pt(test_pop, 2)],
                 ["Theo ngày đăng", "Bài cũ", ng(t["so_bai_cu"]), pt(t["ty_le_popular_cu"], 2)],
                 ["", "Bài mới", ng(t["so_bai_moi"]), pt(t["ty_le_popular_moi"], 2)]], (2,))


def b_do_lech():
    t = doc("tien_xu_ly/tom_tat_do_lech.csv", "phep_va_lop")
    return bang("lrrrr", ["Phép biến đổi", "Số biến lệch, Unpopular", "Số biến lệch, Popular", "Trung vị, Unpopular", "Trung vị, Popular"],
                [[ten, *(str(int(t.loc[f"{k}_{c}", "so_bien_tren_1"])) for c in ("unpopular", "popular")), *(so(t.loc[f"{k}_{c}", "trung_vi"], 2) for c in ("unpopular", "popular"))]
                 for k, ten in (("goc", "Dữ liệu gốc"), ("log1p", "Log1p (14 biến)"), ("yeo_johnson", "Yeo-Johnson"))])


def b_khoang():
    dong = []
    for kieu, ten in (("equal_width", "Chia đều độ rộng"), ("equal_frequency", "Chia đều tần suất")):
        for k in (3, 10):
            r = tim("dac_trung/cau_hinh_roi_rac.csv", kieu=kieu, so_khoang=k, fold=1).iloc[0]
            dong.append([ten, str(k), str(r["so_bien_duoi_danh_nghia"]), str(r["tong_k"]), str(r["so_khoang_rong"])])
    return bang("lrrrr", ["Cách chia", "Số khoảng danh nghĩa", "Số biến có ít khoảng hơn", "Tổng số khoảng", "Khoảng rỗng"], dong, (2,))


# ---------------------------------------------------------------- kết quả trên tập huấn luyện
def b_cv_co_so():
    b = doc("doi_chung/bang_so_sanh.csv", "cau_hinh")
    ma = [("M0b", "M0b"), ("M1", "M1"), ("M1b", "M1b"), ("M2", "M2"), ("M3", "M3"), ("M5_10", "M5"), ("M6_3", "M6"), ("M6_10", "M6_10"), ("M11", "M11"), ("M12", "M12"), ("M13", "M13")]
    return bang("lrrrrrr", ["Mô hình", "Macro-F1", "Accuracy", "ROC-AUC", "Log Loss", "Brier", "ECE"],
                [[TEN[t], *(so(b.loc[m, c]) for c in ("macro_f1", "accuracy", "roc_auc", "log_loss", "brier", "ece"))] for m, t in ma], (1, 5, 8, 9))


def b_hieu_gaussian():
    c = ("macro_f1", "roc_auc", "log_loss", "ece")
    return bang("lrrrr", ["Thay đổi", "Macro-F1", "ROC-AUC", "Log Loss", "ECE"],
                [[t, *(so(mot("gaussian/hieu_theo_fold.csv", "hieu_b_tru_a", a=a, b=b, chi_so=x), 3, True) for x in c)]
                 for a, b, t in (("M1", "M1b", "Chuẩn hóa: M1 → M1b"), ("M1b", "M2", "Log1p: M1b → M2"), ("M1b", "M3", "Yeo-Johnson: M1b → M3"))])


def b_categorical():
    f = "categorical/tong_hop.csv"
    dong = []
    for m, ten in (("M5", "M5: độ rộng"), ("M6", "M6: tần suất")):
        for k in (3, 5, 7, 10):
            t = f"{m}_{k}"
            dong.append([ten, str(k), f"{so(th(f, t, 'macro_f1'))} ± {so(th(f, t, 'macro_f1', 'do_lech_chuan'))}", *(so(th(f, t, c)) for c in ("roc_auc", "log_loss", "ece"))])
    return bang("lrrrrr", ["Cách chia khoảng", "Số khoảng", "Macro-F1", "ROC-AUC", "Log Loss", "ECE"], dong, (4,))


TEN_N1 = {"M1": "M1: dữ liệu gốc", "M3": "M3: Yeo-Johnson", "M6_3": "M6: 3 khoảng", "M6_10": "M6: 10 khoảng"}


def b_underflow():
    f, n = "on_dinh_so/n1_underflow.csv", "on_dinh_so/n1_nhan.csv"
    dong = []
    for m, t in TEN_N1.items():
        d = [t]
        for k in ("float64", "float32"):
            r = tim(f, mo_hinh=m, kieu_so=k, pham_vi="5_fold").iloc[0]
            d += [so(100 * r[c], 2) for c in ("ty_le_it_nhat_mot_lop", "ty_le_it_nhat_mot_lop_0_hoac_duoi_chuan")]
            d.append(ng(mot(n, "nhan_khac_lse_float64_ca_quy_uoc", mo_hinh=m, kieu_so=k, cach="tich_truc_tiep")))
        dong.append(d)
    return bang("lrrrrrr", ["Mô hình", "f64: bằng 0", "f64: 0/dưới chuẩn", "f64: nhãn khác", "f32: bằng 0", "f32: 0/dưới chuẩn", "f32: nhãn khác"], dong)


def b_sai_so():
    f, dong = "on_dinh_so/n1_sai_so_mpmath.csv", []
    for m, t in TEN_N1.items():
        for k in ("float64", "float32"):
            a, b = (tim(f, mo_hinh=m, kieu_so=k, cach=c).iloc[0] for c in ("tich_truc_tiep", "log_sum_exp"))
            dong.append([t, k, str(a["so_bai_nan"]), mu(a["sai_so_p_lon_nhat"]), mu(b["sai_so_p_lon_nhat"])])
    return bang("llrrr", ["Mô hình", "Kiểu số", "Tích: số bài không có kết quả", "Tích: lệch lớn nhất", "Log-Sum-Exp: lệch lớn nhất"], dong, (2, 4, 6))


def b_toi_uu():
    f, dong = "hieu_chinh/o1_day_du.csv", []
    ten = {"alpha_EF3": "$\\alpha$, tần suất, 3 khoảng", "alpha_EF10": "$\\alpha$, tần suất, 10 khoảng", "alpha_EW10": "$\\alpha$, độ rộng, 10 khoảng", "var_smoothing_YJ": "$s$, Yeo-Johnson",
           "T_EF3": "$T$, tần suất, 3 khoảng", "T_EF10": "$T$, tần suất, 10 khoảng"}
    for h, t in ten.items():
        r = mot(f, "nghiem_log10", ham_muc_tieu=h, phuong_phap="Brent")
        dong.append([t, so(r), so(mot(f, "log_loss", ham_muc_tieu=h, phuong_phap="Brent"), 4),
                     *(ng(mot(f, "tong_so_lan_goi", ham_muc_tieu=h, phuong_phap=p)) for p in ("Grid Search", "Lưới nhiều tầng", "Golden Section", "Brent"))])
    return bang("lrrrrrr", ["Hàm mục tiêu", "$\\log_{10}$ nghiệm", "Log Loss", "Lưới đặc", "Lưới nhiều tầng", "Golden Section", "Brent"], dong)


def b_truoc_sau():
    s = so(mot("toi_uu/o1_so_sanh.csv", "nghiem_log10", ham_muc_tieu="var_smoothing_YJ", phuong_phap="Brent")).replace(",", "{,}")
    d = [("M3, $s=10^{-9}$", "gaussian/tong_hop.csv", "M3"), ("M4, $s=10^{" + s + "}$", "toi_uu/tong_hop.csv", "M4"),
         ("M6 3 khoảng, $\\alpha=1$", "categorical/tong_hop.csv", "M6_3"), ("M7 3 khoảng, $\\alpha$ tối ưu", "toi_uu/tong_hop.csv", "M7"),
         ("M6 10 khoảng, $\\alpha=1$", "categorical/tong_hop.csv", "M6_10"), ("M7 10 khoảng, $\\alpha$ tối ưu", "toi_uu/tong_hop.csv", "M7_10")]
    return bang("lrrrr", ["Mô hình", "Macro-F1", "ROC-AUC", "Log Loss", "ECE"], [[t, *(so(th(f, m, c)) for c in ("macro_f1", "roc_auc", "log_loss", "ece"))] for t, f, m in d], (2, 4))


def b_hieu_chinh():
    b, dong = doc("mo_rong/hieu_chinh_2x4.csv"), []
    ten = {"khong": "Không", "temperature": "Temperature", "platt": "Platt", "isotonic": "Isotonic"}
    for r in b.itertuples():
        dong.append([str(r.so_khoang), {"mặc định": "1", "tối ưu": "tối ưu"}[r.alpha], ten[r.hieu_chinh], *(so(getattr(r, c)) for c in ("log_loss", "ece", "macro_f1", "roc_auc"))])
    return bang("rllrrrr", ["Số khoảng", "$\\alpha$", "Hiệu chỉnh", "Log Loss", "ECE", "Macro-F1", "ROC-AUC"], dong, (4, 8, 12))


def b_nested():
    b = doc("nested/nested_fold.csv")
    cot = ["macro_f1_ngoai_tai_0.5", "macro_f1_ngoai_tai_tau", "log_loss"]
    dong = [[str(r["fold"]), "M6, 10 khoảng", so(r["T"], 2), so(r["tau"]), *(so(r[c], 4) for c in cot)] for _, r in b.iterrows()]
    assert set(b["cau_hinh"]) == {"M6_10"}
    return bang("rlrrrrr", ["Fold ngoài", "Cấu hình được chọn", "$T$", "$\\tau$", "Macro-F1 tại 0,5", "Macro-F1 tại $\\tau$", "Log Loss"],
                dong + [["TB", "", so(b["T"].mean(), 2), so(b["tau"].mean()), *(so(b[c].mean(), 4) for c in cot)]], (5,))


def b_ung_vien():
    b, n = doc("nested/chon_mo_hinh_cuoi.csv"), doc("nested/nguong_theo_ung_vien.csv", "cau_hinh")
    ten = lambda m: {"M3": "Gaussian, Yeo-Johnson", "M11": "Mixed NB"}.get(m) or f"Categorical, {'độ rộng' if m.startswith('M5') else 'tần suất'}, {m.split('_')[1]} khoảng"
    dong = [[("\\textbf{%s}" if r.duoc_chon else "%s") % ten(r.cau_hinh), so(r.macro_f1, 4), so(r.log_loss, 4), "có" if r.ung_vien else "không", so(n.loc[r.cau_hinh, "long_tang"], 4, True), f"{n.loc[r.cau_hinh, 'so_fold_long_tang']}/5"]
            for r in b.itertuples()]
    return bang("lrrlrr", ["Ứng viên (đã hiệu chỉnh)", "Macro-F1", "Log Loss", "Trong dung sai", "Tăng nhờ $\\tau$", "Số fold tăng"], dong)


def b_chon_bien():
    b, dong = doc("bo_tro/m8_tong_hop.csv"), []
    for cach, pb, t in (("mi", "alpha của M7", "3 khoảng, $\\alpha$ của M7; MI"), ("mrmr", "alpha của M7", "3 khoảng, $\\alpha$ của M7; mRMR"), ("mi", "_10a1", "10 khoảng, $\\alpha=1$; MI"), ("mrmr", "_10a1", "10 khoảng, $\\alpha=1$; mRMR")):
        x = b[(b["cach"] == cach) & (b["phien_ban"] == pb)].set_index("k")
        dong.append([t, *(f"{so(x.loc[k, 'macro_f1'])} / {so(x.loc[k, 'log_loss'])}" for k in (10, 20, 30, 40, 58))])
    return bang("lrrrrr", ["Cấu hình và cách chọn", "10 biến", "20 biến", "30 biến", "40 biến", "58 biến"], dong, (2,))


def b_bo_dac_trung():
    b = doc("bo_tro/a1_tong_hop.csv", "cau_hinh")
    return bang("lrrr", ["Mô hình", "FS0 (58 biến)", "FS1 (62 biến)", "FS2 (47 biến; M3: 58)"],
                [[TEN[m], *(f"{so(b.loc[f'{m}@{s}', 'macro_f1'])} / {so(b.loc[f'{m}@{s}', 'roc_auc'])}" for s in ("FS0", "FS1", "FS2"))] for m in ("M3", "M6", "M6_10", "M11")])


def b_a2():
    b, dong = doc("bo_tro/a2_tong_hop.csv", "cau_hinh"), []
    for m, t in (("M1", TEN["M1"]), ("M3", TEN["M3"]), ("M6", TEN["M6"]), ("M10_10", "10 khoảng, Temperature"), ("M11", TEN["M11"]), ("M12", TEN["M12"])):
        a, c = b.loc[m], b.loc[f"{m}-12"]
        dong.append([t, so(a["macro_f1"]), so(c["macro_f1"]), so(c["macro_f1"] - a["macro_f1"], 3, True), so(a["roc_auc"]), so(c["roc_auc"]), so(a["log_loss"]), so(c["log_loss"])])
    return bang("lrrrrrrr", ["Mô hình", "F1, đủ", "F1, bỏ 12", "Thay đổi", "AUC, đủ", "AUC, bỏ 12", "LL, đủ", "LL, bỏ 12"], dong)


def b_mo_rong():
    b = doc("mo_rong/tong_hop.csv", "cau_hinh")
    d = [("M10_10", "Tần suất, 10 khoảng, Temperature"), ("E1_T", "MDLP, Temperature"), ("M3", "Gaussian, Yeo-Johnson, không PCA"), ("E2_YJ_80", "Yeo-Johnson, PCA giữ 80\\% phương sai"), ("E2_YJ_95", "Yeo-Johnson, PCA giữ 95\\% phương sai")]
    return bang("lrrr", ["Cấu hình", "Macro-F1", "ROC-AUC", "Log Loss"], [[t, *(so(b.loc[m, c]) for c in ("macro_f1", "roc_auc", "log_loss"))] for m, t in d], (2,))


# ---------------------------------------------------------------- kết quả trên tập kiểm tra
def dong_test(m):
    r = tim("phan_tich/ket_qua_chinh.csv", mo_hinh=m).iloc[0]
    return [TEN[m], so(r["cv_macro_f1"]), so(r["cv_log_loss"]), so(r["test_macro_f1"]), ktc(r["test_macro_f1_duoi"], r["test_macro_f1_tren"]), *(so(r[c]) for c in ("test_accuracy", "test_roc_auc", "test_log_loss", "test_ece"))]


DAU_TEST = ["Mô hình", "CV F1", "CV LL", "Macro-F1", "KTC 95\\%", "Accuracy", "AUC", "Log Loss", "ECE"]


def b_test():
    return bang("lrrrlrrrr", DAU_TEST, [dong_test(m) for m in ("M0b", "M1", "M1b", "M2", "M3", "M6", "M7", "M10", "M11", "M6_10", "M9", "M12", "M13")], (1, 5, 10, 11))


def b_test_phu():
    return bang("lrrrlrrrr", DAU_TEST, [dong_test(m) for m in ("M0", "M4", "M5", "M7_10", "M8", "M10b", "M10c", "M10b_10", "M10c_10", "M9_05")])


CAP = {("M1b", "M3"): "Yeo-Johnson: M1b → M3", ("M3", "M6"): "Rời rạc hóa: M3 → M6", ("M6_10", "M11"): "Hỗn hợp: M6, 10 khoảng → M11", ("M6", "M7"): "Tối ưu $\\alpha$: M6 → M7",
       ("M7", "M10"): "Temperature: M7 → M10", ("M9_05", "M9"): "Ngưỡng: 0,5 → $\\tau$ của M9"}


def p_so(p):
    return "1" if p >= 1 else so(p, 4 if p < 0.01 else 3)


def b_kiem_dinh():
    dong = []
    for (a, b), t in CAP.items():
        r = tim("kiem_thu/test/kiem_dinh.csv", a=a, b=b).iloc[0]
        dong.append([t, {"macro_f1": "F1", "log_loss": "LL"}[r["chi_so"]], so(r["gia_tri_a"]), so(r["gia_tri_b"]), so(r["hieu_b_tru_a"], 4, True), ktc(r["ktc95_duoi"], r["ktc95_tren"], 4),
                     p_so(r["p"]), p_so(r["p_holm"]), "có" if r["bac_bo"] else "chưa đủ"])
    return bang("llrrrlrrl", ["Bước", "Chỉ số", "Trước", "Sau", "Hiệu", "KTC 95\\%", "$p$", "$p$ Holm", "Khác biệt"], dong)


def dong_ab(f, a, b, t, **loc):
    r = tim(f, a=a, b=b, **loc).iloc[0]
    return [t, so(r["macro_f1_hieu"], 4, True), ktc(r["macro_f1_duoi"], r["macro_f1_tren"], 4), so(r["log_loss_hieu"], 4, True), ktc(r["log_loss_duoi"], r["log_loss_tren"], 4)]


DAU_AB = ["Hiệu Macro-F1", "KTC 95\\%", "Hiệu Log Loss", "KTC 95\\%"]


def b_doi_chung():
    f = "kiem_thu/test/ablation.csv"
    return bang("lrlrl", ["Đối chứng trừ mô hình cuối", *DAU_AB], [dong_ab(f, "M9", "M12", "Logistic Regression"), dong_ab(f, "M9", "M13", "Random Forest")])


def b_ablation():
    f = "kiem_thu/test/ablation.csv"
    d = [("M1", "M1b", "Chuẩn hóa: M1 → M1b"), ("M1b", "M2", "Log1p: M1b → M2"), ("M3", "M4", "Tối ưu $s$: M3 → M4"), ("M5", "M6_10", "Tần suất thay độ rộng, 10 khoảng"), ("M6", "M6_10", "M6: 3 → 10 khoảng"),
         ("M7", "M8", "Chọn 30 biến: M7 → M8"), ("M6_10", "M10_10", "Temperature, 10 khoảng"), ("M10", "M10b", "Platt thay Temperature"), ("M10", "M10c", "Isotonic thay Temperature")]
    return bang("lrlrl", ["Thay đổi", *DAU_AB], [dong_ab(f, *x) for x in d])


def b_thoi_gian():
    """T1 (gộp) và T2."""
    a, b = doc("kiem_thu/t1/chi_so.csv", "mo_hinh"), doc("kiem_thu/t2/chi_so.csv", "mo_hinh")
    dong = []
    for m in ("M1", "M3", "M6", "M7", "M10", "M9", "M12"):
        d = [TEN[m]]
        for x in (a, b):
            d += [so(x.loc[m, "macro_f1"]), ktc(x.loc[m, "macro_f1_duoi"], x.loc[m, "macro_f1_tren"]), so(x.loc[m, "roc_auc"]), so(x.loc[m, "log_loss"])]
        dong.append(d)
    return bang("lrlrrrlrr", ["Mô hình", "T1 F1", "KTC 95\\%", "T1 AUC", "T1 LL", "T2 F1", "KTC 95\\%", "T2 AUC", "T2 LL"], dong)


def b_cua_so():
    k, c = doc("phan_tich/kham_pha_t1_ty_le_doan.csv", "cua_so"), doc("kiem_thu/t1/chi_so_cua_so.csv")
    f1 = lambda i, m: so(c[(c["cua_so"] == i) & (c["mo_hinh"] == m)]["macro_f1"].iloc[0])
    phu = [m for m in c["mo_hinh"].unique() if m.startswith("M7") and m != "M7"]
    assert len(phu) == 1
    return bang("rrrrrrrrr", ["Cửa sổ", "Bài học", hai("Popular lúc", "học (\\%)"), hai("Popular lúc", "chấm (\\%)"), hai("M7 đoán", "Popular (\\%)"), hai("F1,", "M7"), hai("F1, M7,", "$\\alpha$ theo cỡ"), hai("F1,", "M9"), hai("F1,", "M12")],
                [[str(i), ng(r["so_bai_hoc"]), pt(r["ty_le_popular_hoc"]), pt(r["ty_le_popular_cham"]), pt(r["doan_M7"]), f1(i, "M7"), f1(i, phu[0]), f1(i, "M9"), f1(i, "M12")] for i, r in k.iterrows()])


def b_m9_m12():
    f = "phan_tich/kham_pha_t1_m9_m12.csv"
    return bang("lrlrl", ["Cửa sổ", *DAU_AB], [dong_ab(f, "M12", "M9", {"2-5": "Gộp 2–5"}.get(c, c), cua_so=c) for c in ("1", "2", "3", "4", "5", "2-5")], (5,))


def b_chu_de():
    f, k = "phan_tich/loi_theo_nhom.csv", doc("phan_tich/kham_pha_chu_de.csv", "chu_de")
    b = tim(f, mo_hinh="M9", nhom="chu_de").sort_values("so_bai", ascending=False)
    return bang("lrrrrrrrr", ["Chủ đề", "Số bài", "Popular (\\%)", "M9 đoán (\\%)", "Accuracy", "Macro-F1", "$\\bar p$, M9", "$\\bar p$, M12", "Recall, M9"],
                [[r.gia_tri, ng(r.so_bai), pt(r.ty_le_popular), pt(r.ty_le_doan_popular), so(r.accuracy), so(r.macro_f1), so(k.loc[r.gia_tri, "p_trung_binh_M9"]), so(k.loc[r.gia_tri, "p_trung_binh_M12"]), so(k.loc[r.gia_tri, "recall_M9"])]
                 for r in b.itertuples()])


def b_vung():
    f, dong = "phan_tich/loi_theo_nhom.csv", []
    for m in ("M9", "M12", "M13"):
        for v, t in (("1200-1600", "1.200–1.600"), ("ngoài vùng", "Ngoài vùng")):
            r = tim(f, mo_hinh=m, gia_tri=v).iloc[0]
            dong.append([TEN[m], t, ng(r["so_bai"]), *(so(r[c]) for c in ("accuracy", "macro_f1", "roc_auc", "log_loss"))])
    return bang("llrrrrr", ["Mô hình", "Lượt chia sẻ", "Số bài", "Accuracy", "Macro-F1", "AUC", "Log Loss"], dong, (2, 4))


def b_tu_tin():
    b = doc("kiem_thu/test/tu_tin.csv", "mo_hinh")
    return bang("lrrrr", ["Mô hình", "Số bài tin từ 0,8", "Số bài sai", "Tỷ lệ sai (\\%)", "Độ tin trung bình (\\%)"],
                [[TEN[m], ng(b.loc[m, "so_bai_tu_tin"]), ng(b.loc[m, "so_bai_sai"]), pt(b.loc[m, "ty_le_sai"]), pt(b.loc[m, "do_tu_tin_trung_binh"])] for m in ("M3", "M9", "M12", "M13")])


def b_do_ben():
    b, dong = doc("phan_tich/do_ben.csv", "mo_hinh"), []
    for m in ("M1", "M3", "M6", "M7", "M12", "M9"):
        r = b.loc[m]
        dong.append([TEN[m] + (" (và M10)" if m == "M6" else ""), *(so(r[f"macro_f1_{c}"]) + ("" if m == "M9" else f" ({int(r[f'hang_{c}'])})") for c in ("cv", "t1", "t2", "a2"))])
    return bang("lrrrr", ["Mô hình", "Kiểm định chéo", "T1", "T2", "Bỏ 12 biến (CV)"], dong, (5,))


def b_gia_thuyet():
    k = lambda a, b: tim("kiem_thu/test/kiem_dinh.csv", a=a, b=b).iloc[0]
    h = lambda a, b: f"hiệu {so(k(a, b)['hieu_b_tru_a'], 4, True)}; $p$ Holm {p_so(k(a, b)['p_holm'])}"
    l2 = tim("kiem_thu/test/ablation.csv", a="M1b", b="M2").iloc[0]["macro_f1_hieu"]
    u = lambda m: pt(mot("on_dinh_so/n1_underflow.csv", "ty_le_it_nhat_mot_lop", mo_hinh=m, kieu_so="float32", pham_vi="5_fold"))
    g = doc("hieu_chinh/o1_day_du.csv")
    hai, nt = (g[g["phuong_phap"].isin(x)]["tong_so_lan_goi"] for x in (["Golden Section", "Brent"], ["Lưới nhiều tầng"]))
    d = [["H1a", "Log1p hoặc Yeo-Johnson tốt hơn chỉ chuẩn hóa", "Được ủng hộ", f"Yeo-Johnson: {h('M1b', 'M3')}. Log1p: {so(l2, 4, True)} (mô tả)"],
         ["H1b", "Categorical NB tốt hơn Gaussian NB", "Chưa đủ bằng chứng", f"M3 → M6: {h('M3', 'M6')}"],
         ["H1c", "Mixed NB không kém nhánh đơn tốt nhất", "Chưa đủ bằng chứng", f"M6 (10 khoảng) → M11: {h('M6_10', 'M11')}; không có biên ``không kém'' đặt trước"],
         ["H2", "Miền log loại bỏ underflow; lợi ích tăng khi nhiều đặc trưng hoặc dùng float32", "Được ủng hộ", f"float32: tích bằng 0 ở {u('M1')}\\% số bài của M1, {u('M3')}\\% của M3; Log-Sum-Exp không có bài nào. Dữ liệu tổng hợp: mốc về 0 quanh 73 đặc trưng (float32) và 525 đặc trưng (float64)"],
         ["H3", "Golden Section và Brent đạt Log Loss ngang lưới dày với ít lần gọi hơn", "Được ủng hộ", f"{hai.min()}–{hai.max()} lần gọi so với hơn 1.000 của lưới đặc và {nt.min()}–{nt.max()} của lưới nhiều tầng"],
         ["H4a", "Temperature Scaling giảm Log Loss ít nhất ngang tối ưu $\\alpha$, không đổi nhãn ở 0,5", "Được ủng hộ", f"M7 → M10: {h('M7', 'M10')}"],
         ["H4b", "Ngưỡng tối ưu cải thiện Macro-F1 so với 0,5", "Không được ủng hộ", f"M9: {h('M9_05', 'M9')}"]]
    c = lambda w: f">{{\\raggedright\\arraybackslash}}p{{{w}cm}}"
    return bang("l" + c(4.9) + c(2.5) + c(5.9), ["Mã", "Giả thuyết", "Kết luận", "Bằng chứng"], d)


def b_tham_so_khoa():
    m = khoa_json()["mo_hinh"]
    a = m["M7"]["alpha"]
    d = [["M1, M1b, M2, M3", "$s=10^{-9}$", "Mặc định"], ["M4", f"$s$ = {so(m['M4']['var_smoothing'])}", "Brent, cực tiểu Log Loss"], ["M5", "Chia đều độ rộng, 10 khoảng, $\\alpha=1$", "Quy tắc chung"],
         ["M6", "Chia đều tần suất, 3 khoảng, $\\alpha=1$", "Quy tắc chung, Log Loss trước hiệu chỉnh"], ["M7", f"Như M6, $\\alpha$ = {ng(a)}{so(a % 1, 1)[1:]}", "Brent, cực tiểu Log Loss"],
         ["M8", "Như M7, 30 biến theo Mutual Information", "Quy tắc chung"], ["\\textbf{M9}", f"Tần suất, 10 khoảng, $\\alpha=1$, $T$ = {so(m['M9']['hieu_chinh']['T'])}, $\\tau$ = {so(m['M9']['tau'])}", "Quy tắc chung, Log Loss sau hiệu chỉnh"],
         ["M10", f"Như M6, $T$ = {so(m['M10']['hieu_chinh']['T'])}", "Brent, dự đoán ngoài fold"], ["M10b", f"Như M6, $A$ = {so(m['M10b']['hieu_chinh']['A'])}, $B$ = {so(m['M10b']['hieu_chinh']['B'])}", "Newton, dự đoán ngoài fold"],
         ["M10c", "Như M6, hàm bậc thang", "Dự đoán ngoài fold"], ["M11", "10 khoảng, $\\alpha=1$, $s=10^{-9}$, ngưỡng lặp 5\\%", "Cố định trong đề cương"],
         ["M12", "$C=1$, tối đa 2.000 vòng lặp", "Mặc định"], ["M13", "300 cây, ít nhất 5 bài mỗi lá", "Cố định trong đề cương"]]
    assert m["M9"]["so_khoang"] == 10 and m["M13"]["so_cay"] == 300 and m["M12"]["so_vong"] == 2000 and m["M8"]["chon_bien"]["k"] == 30
    return bang("lll", ["Mô hình", "Giá trị đã khóa", "Cách chọn"], d)


TEN_CT = {"C0": "C0: mô hình cuối", "C1": "C1: thêm trọng số", "C2": "C2: thêm tiêu đề", "C3": "C3: cả hai", "M12": TEN["M12"], "M12_TD": "M12 thêm tiêu đề",
          "M13": TEN["M13"], "M13_TD": "M13 thêm tiêu đề"}


def b_cai_tien():
    cv = doc("cai_tien/chi_so_fold.csv").groupby("cau_hinh")[["macro_f1", "roc_auc", "log_loss"]].mean()
    tg = tim("cai_tien/thoi_gian_cua_so.csv", cua_so="gộp").set_index("cau_hinh")
    return bang("lrrrrrr", ["Cấu hình", "Macro-F1", "AUC", "Log Loss", "Macro-F1, thời gian", "AUC, thời gian", "Log Loss, thời gian"],
                [[v] + [so(b.loc[k, c]) for b in (cv, tg) for c in ("macro_f1", "roc_auc", "log_loss")] for k, v in TEN_CT.items()])


def b_cai_tien_cap():
    dong = []
    for a, b in (("C0", "C1"), ("C0", "C2"), ("C1", "C3")):
        for c, ten in (("log_loss", "Log Loss"), ("macro_f1", "Macro-F1")):
            f = tim("cai_tien/hieu_theo_fold.csv", a=a, b=b, chi_so=c).iloc[0]["so_fold_b_lon_hon"]
            r = [tim(f"cai_tien/{t}.csv", a=a, b=b, chi_so=c).iloc[0] for t in ("cap_5_fold", "cap_thoi_gian", "cap_thoi_gian_tu_cua_so_2")]
            dong.append([f"{a} → {b}", ten, f"{5 - f if c == 'log_loss' else f}/5"] + [f"{so(x['hieu'], 4, True)} {ktc(x['duoi'], x['tren'], 4)}" for x in r])
    return bang("llclll", ["Cặp", "Chỉ số", "Fold tốt hơn", "5 fold", "Theo thời gian", "Cửa sổ 2–5 (khám phá)"], dong)


def b_muc_phat():
    dong, tm = [], "muc_phat_thoi_gian/"
    for a, b in (("C0", "C1"), ("C0", "C4"), ("C1", "C4")):
        for c, ten in (("log_loss", "Log Loss"), ("macro_f1", "Macro-F1")):
            r = [tim(f"{tm}cap_{t}.csv", a=a, b=b, chi_so=c).iloc[0] for t in ("5_fold", "6_khoi", "10_khoi")]
            dong.append([f"{a} → {b}", ten] + [f"{so(x['hieu'], 4, True)} {ktc(x['duoi'], x['tren'], 4)}" for x in r])
    return bang("lllll", ["Cặp", "Chỉ số", "5 fold", "Thời gian, 6 khối", "Thời gian, 10 khối"], dong)


NC = "nghien_cuu/"


def b_nghien_cuu():
    dong, ten = [], ("C0", "TB_3", "M13", "GBM")
    for nhan, f, loc, doi in (("Chia ngẫu nhiên", "xac_nhan_chi_so", {"cach": "ngau_nhien"}, {"GBM": "GBM_HB"}), ("Thời gian, 6 khối", "xac_nhan_chi_so", {"cach": "thoi_gian"}, {"GBM": "GBM_HB"}),
                              ("Học lại mỗi 30 ngày", "hang_thang_tong_hop", {"tre": 0}, {"GBM": "GBM_HB"}), ("Học lại mỗi 30 ngày, trễ 30 ngày", "hang_thang_tong_hop", {"tre": 30}, {"GBM": "GBM_HB"})):
        for c, tc in (("log_loss", "Log Loss"), ("macro_f1", "Macro-F1")):
            dong.append([nhan if c == "log_loss" else "", tc] + [so(mot(f"{NC}{f}.csv", c, cau_hinh=doi.get(m, m), **loc)) for m in ten])
    return bang("llrrrr", ["Cách chấm", "Chỉ số", "C0", "TB3", "Random Forest", "Gradient Boosting"], dong, (2, 4, 6))


def b_nghien_cuu_buoc():
    return bang("lrrr", ["Bước", "Log Loss, 5 fold", "Macro-F1, 5 fold", "Log Loss, học lại mỗi 30 ngày"],
                [[v, so(o(NC + "phat_trien.csv", "cau_hinh", k, "5_fold_log_loss"), 4), so(o(NC + "phat_trien.csv", "cau_hinh", k, "5_fold_macro_f1"), 4),
                  so(o(NC + "do_ben_thanh_phan.csv", "cau_hinh", k, "log_loss"), 4)]
                 for k, v in (("C0", "C0: mô hình cuối"), ("C1", "+ trọng số riêng"), ("K20", "+ 20 khoảng"), ("K20_S8", "+ phụ thuộc một cha"),
                              ("K20_S8_HB", "+ thứ hạng gần đây"), ("TB_3", "TB3: trung bình ba mô hình"))])


DLN = "nghien_cuu_du_lieu/"


def b_nb_chon_bien():
    dong = []
    for cach, nhan in (("ngau_nhien", "Chia ngẫu nhiên"), ("hang_thang", "Học lại mỗi 30 ngày")):
        for c, tc in (("log_loss", "Log Loss"), ("macro_f1", "Macro-F1")):
            r = tim(DLN + "kiem_chung_kiem_dinh.csv", b="SEL20_LICH_BO", cach=cach, chi_so=c).iloc[0]
            dong.append([nhan if c == "log_loss" else "", tc] + [so(mot(DLN + "kiem_chung_chi_so.csv", c, cau_hinh=m, cach=cach)) for m in ("C0", "SEL20_LICH_BO", "TB_3")]
                        + [f"{so(r['hieu'], 3, True)} {ktc(r['ktc_duoi'], r['ktc_tren'], 3)}"])
    return bang("llrrrl", ["Cách chấm", "Chỉ số", "C0", "NB chọn biến", "TB3", "NB chọn biến trừ C0"], dong, (2,))


KTC2 = "kiem_thu_cai_tien/"


def b_cham_cai_tien():
    ten = {"M9": "Mô hình cuối (M9)", "M12": "Logistic Regression", "M13": "Random Forest", "SEL20_LICH_BO": "NB chọn biến", "GT_HX_DP": "NB lân cận", "TB_HX_DP": "NB tổ hợp"}
    dong = []
    for m, t in ten.items():
        r = tim(KTC2 + "chi_so.csv", mo_hinh=m).iloc[0]
        q = tim(KTC2 + "kiem_dinh.csv", a="M9", b=m, chi_so="log_loss") if m.isupper() and "_" in m else []
        dong.append([t, so(r["macro_f1"]), ktc(r["macro_f1_duoi"], r["macro_f1_tren"], 3), so(r["roc_auc"]), so(r["log_loss"]),
                     f"{so(q.iloc[0]['hieu'], 3, True)} {ktc(q.iloc[0]['ktc_duoi'], q.iloc[0]['ktc_tren'], 3)}" if len(q) else "--"])
    return bang("lrlrrl", ["Mô hình", "Macro-F1", "KTC 95\\%", "AUC", "Log Loss", "Log Loss trừ M9"], dong, (3,))


KTT = "kiem_thu_cai_tien_thoi_gian/"


def b_cai_tien_thoi_gian():
    ten = {"M9_hoc_lai_T": "Mô hình cuối, học lại $T$", "M12": "Logistic Regression", "M13": "Random Forest", "SEL20_LICH_BO": "NB chọn biến", "GT_HX_DP": "NB lân cận", "TB_HX_DP": "NB tổ hợp"}
    dong = []
    for m, t in ten.items():
        o = [t]
        for p in ("t1", "t2"):
            r = tim(KTT + "chi_so.csv", phan=p, nhom="tat_ca", mo_hinh=m).iloc[0]
            o += [so(r["macro_f1"]), so(r["log_loss"])]
            if m in ("SEL20_LICH_BO", "GT_HX_DP", "TB_HX_DP"):
                q = tim(KTT + "hieu.csv", phan=p, nhom="tat_ca", a="M9_hoc_lai_T", b=m, chi_so="log_loss").iloc[0]
                o.append(f"{so(q['hieu'], 3, True)} ({'đạt' if q['dat'] else 'chưa đạt'})")
            else:
                o.append("--")
        dong.append(o)
    return bang("lrrlrrl", ["Mô hình", "T1: F1", "Log Loss", "Hiệu", "T2: F1", "Log Loss", "Hiệu"], dong, (3,))


BANG = {k[2:]: f for k, f in list(globals().items()) if k.startswith("b_")}

# ---------------------------------------------------------------- kiểm số trong lời văn
# Hằng số của giao thức, công thức, ví dụ tính tay và số trích từ tài liệu. Số đo của đề tài không nằm ở đây.
HANG_SO = {
    "ngưỡng nhãn, vùng sát ngưỡng, ví dụ hai bài sát ngưỡng": ("1.400", "1.200", "1.600", "1.300", "1.500"),
    "giao thức kiểm định và bootstrap": ("0,05", "10.000", "10.001", "1.000", "2.000"),
    "ngưỡng mặc định, bước lưới, mức tương quan, mức tự tin": ("0,5", "0,8", "0,99", "0,7"),
    "IEEE 754: mức tích bị làm tròn về 0 trong thang log": ("745,1", "104,0", "−745,1", "−104,0"),
    "ví dụ Log-Sum-Exp với s = (−1000; −1001)": ("1,367879", "0,313262", "−0,313262", "−999,686738", "0,731059", "0,268941"),
    "ROC-AUC của mô hình cuối, nói tròn": ("0,70",),
    "tỷ lệ vàng": ("0,618",),
    "file .names: số bản ghi, kết quả của tác giả": ("39.797", "0,73"),
}


def so_loi_van():
    """Các số chỉ có trong lời văn; mỗi số lấy từ một ô có tên."""
    tk, ch, ct = (doc(f, "chi_tieu")["gia_tri"] for f in ("du_lieu/thong_ke.csv", "chia_du_lieu/thong_ke.csv", "eda/cau_truc.csv"))
    hc, ht, hd = "hieu_chinh/hieu_theo_fold.csv", "toi_uu/hieu_theo_fold.csv", "doi_chung/hieu_theo_fold.csv"
    hai_dau = lambda v, n: so(v, n, True) + " " + so(abs(v), n)
    h = lambda f, a, b, c, n=3: hai_dau(mot(f, "hieu_b_tru_a", a=a, b=b, chi_so=c), n)
    hh = lambda f, a, b, *cs: " ".join(h(f, a, b, c) for c in cs)
    kq, tn = doc("phan_tich/ket_qua_chinh.csv", "mo_hinh"), doc("bo_tro/a2_tong_hop.csv", "cau_hinh")
    tt, t1, t2 = (doc(f"kiem_thu/{p}/chi_so.csv", "mo_hinh") for p in ("test", "t1", "t2"))
    ab = lambda f, a, b: tim(f, a=a, b=b).iloc[0]
    kh = lambda r, c, n=4, dao=1: " ".join(hai_dau(dao * r[f"{c}_{x}"], n) for x in ("hieu", "duoi", "tren"))
    tu_tin = lambda f, m, c: o(f, "cau_hinh", m, c)
    pop, ngay = doc("eda/popular_theo_chu_de.csv", "nhom")["ty_le_popular"], doc("eda/popular_theo_ngay.csv", "nhom")["ty_le_popular"]
    lech = lambda b: " ".join(so(mot("tien_xu_ly/do_lech.csv", c, bien=b), 2) for c in ("goc_chung", "log1p_chung", "yeo_johnson_chung"))
    nl, nt = doc("nested/lac_quan.csv", "uoc_luong"), doc("nested/nguong_theo_ung_vien.csv", "cau_hinh")
    n2 = doc("on_dinh_so/n2_underflow.csv").set_index(["d", "kieu_so"])
    ew = tim("toi_uu/o1_khao_sat.csv", ham_muc_tieu="alpha_EW10", log10_tham_so=3.5).iloc[0]
    sb = tim("hieu_chinh/o1_day_du.csv", ham_muc_tieu="alpha_EW10", phuong_phap="Brent").iloc[0]
    kcd = doc("phan_tich/kham_pha_chu_de.csv")
    return {
        "bản ghi": " ".join(ng(tk[x]) for x in ("so_ban_ghi_goc", "so_ban_ghi_sach", "popular", "unpopular", "so_bai_khong_noi_dung", "so_bai_khong_chu_de", "kw_min_min_so_gia_tri_am")),
        "tỷ lệ hai lớp": pt(tk["popular"] / tk["so_ban_ghi_sach"], 2) + " " + pt(tk["unpopular"] / tk["so_ban_ghi_sach"], 2),
        "chia": " ".join(ng(ch[x]) for x in ("so_bai_test_trong_phan_cu", "so_bai_moi_trong_train", "so_bai_fold_0")) + " " + pt(ch["so_bai_moi_trong_train"] / ch["so_bai_moi"]),
        "tỷ lệ Popular": " ".join(pt(ch[x]) for x in ("ty_le_popular_train", "ty_le_popular_cu", "ty_le_popular_moi")),
        "shares trong train": f"{so(ct['shares_trung_binh'], 0)[:1]}.{so(ct['shares_trung_binh'], 0)[1:]} {ng(ct['so_bai_dung_1400_shares'])} {pt(ct['so_bai_dung_1400_shares'] / ct['so_bai'])} {ng(ct['so_bai_khong_chu_de'])}",
        "Popular theo chủ đề, ngày (train)": " ".join(pt(v) for v in (pop["Mạng xã hội"], pop["Thế giới"], ngay["Thứ Bảy"], ngay["Chủ nhật"], ngay.iloc[:5].min(), ngay.iloc[:5].max())),
        "độ lệch kw_avg_avg, num_hrefs": lech("kw_avg_avg") + " " + lech("num_hrefs"),
        "lambda": " ".join(so(o("tien_xu_ly/lambda.csv", "bien", b, "lambda_train"), 2) for b in ("n_non_stop_words", "global_rate_negative_words")),
        "tương quan lớn nhất": " ".join(so(v, 3) for v in doc("eda/cap_tuong_quan.csv")["r"].head(3)),
        "M1: recall trên CV (%)": pt(th("gaussian/tong_hop.csv", "M1", "recall")),
        "|log-odds| trung vị, lớn nhất": " ".join(so(tu_tin("gaussian/muc_tu_tin.csv", m, "trung_vi_abs_log_odds"), 2) for m in ("M1", "M1b")) + " " + so(tu_tin("gaussian/muc_tu_tin.csv", "M3", "lon_nhat_abs_log_odds"), 1)
        + " " + so(tu_tin("categorical/muc_tu_tin.csv", "M6_10", "lon_nhat_abs_log_odds"), 1),
        "M3 rất tự tin (%)": " ".join(pt(tu_tin("gaussian/muc_tu_tin.csv", "M3", c)) for c in ("ty_le_rat_tu_tin", "do_dung_khi_do")),
        "M1 → M3": so(th("gaussian/tong_hop.csv", "M3", "macro_f1") - th("gaussian/tong_hop.csv", "M1", "macro_f1")),
        "M6_10 → M11": hh(hd, "M6_10", "M11", "roc_auc", "ece", "log_loss"),
        "M6_10 → M13, M12": hh(hd, "M6_10", "M13", "macro_f1", "roc_auc") + " " + hh(hd, "M6_10", "M12", "macro_f1", "roc_auc"),
        "s của quy tắc; M6_3 kém": so(o("nested/chon_mo_hinh_cuoi.csv", "cau_hinh", "M6_10", "nguong_s"), 4) + " " + so(o("categorical/chon_nhanh.csv", "cau_hinh", "M6_3", "kem_cao_nhat"), 4),
        "K khai dư, alpha lớn": " ".join(so(v) for v in doc("categorical/anh_huong_k.csv").groupby("cau_hinh")["macro_f1"].mean()),
        "N1 điểm log": so(o("on_dinh_so/n1_diem_log.csv", "mo_hinh", "M1", "phan_vi_50"), 1) + " " + so(o("on_dinh_so/n1_diem_log.csv", "mo_hinh", "M6_3", "nho_nhat"), 1),
        "N1 lệch float32, 10 khoảng": so(mot("on_dinh_so/n1_sai_so_mpmath.csv", "sai_so_p_lon_nhat", mo_hinh="M6_10", kieu_so="float32", cach="tich_truc_tiep")),
        "N2 (%)": " ".join(pt(n2.loc[(d, k), c]) for d, k in ((100, "float32"), (1000, "float64"), (525, "float64")) for c in ("do_dung_tich", "do_dung_lse", "ty_le_lop_dung_bang_0")),
        "equal-width: nghiệm suy biến": so(sb["log_loss_suy_bien"], 4) + " " + so(sb["nghiem_suy_bien"], 2) + " " + so(th("m0/tong_hop.csv", "M0b", "log_loss"), 4) + " " + so(ew["log_loss"]),
        "tỷ số số lần gọi so với lưới nhiều tầng": ti_so_goi(),
        "tối ưu làm giảm Macro-F1": " ".join(h(ht, a, b, "macro_f1") for a, b in (("M3", "M4"), ("M6_3", "M7"), ("M6_10", "M7_10"))),
        "α tối ưu trong fold → Temperature": hh(hc, "M7_long", "M10", "log_loss", "macro_f1", "roc_auc") + " " + hh(hc, "M7_long_10", "M10_10", "log_loss", "macro_f1"),
        "M10 → M10 10 khoảng": hh(hc, "M10", "M10_10", "log_loss", "macro_f1", "roc_auc"),
        "M3 với Platt": so(th("hieu_chinh/tong_hop.csv", "M3_Platt", "macro_f1")),
        "isotonic ở mức chặn": so(o("mo_rong/isotonic_muc_chan.csv", "cau_hinh", "M7_long_Isotonic", "dong_gop_log_loss")),
        "nested: lạc quan": f"{so(nl['macro_f1'].iloc[0] - nl['macro_f1'].iloc[2], 4)} {so(nl['macro_f1'].iloc[0], 4)} {so(nt.loc['M6_10', 'do_lech_chuan_long_tang'], 4)}",
        "nested: ngưỡng của M3": so(nt.loc["M3", "macro_f1_tai_0.5"]) + " " + so(nt.loc["M3", "long_tai_tau"]),
        "M11 kém M6_10": so(o("nested/chon_mo_hinh_cuoi.csv", "cau_hinh", "M11", "kem_cao_nhat"), 4),
        "A2: bỏ từng nhóm": " ".join(so(tn.loc["M6_10", "macro_f1"] - tn.loc[x, "macro_f1"]) for x in ("M6_10 bỏ kw", "M6_10 bỏ self_reference", "M6_10-12")) + " " + so(tn.loc["M6_10", "roc_auc"] - tn.loc["M6_10-12", "roc_auc"]) + " " + so(tn.loc["M6_10 chỉ 12 biến", "macro_f1"]),
        "mô phỏng sai loại I (%)": " ".join(pt(float(v), 2) for v in re.findall(r"0\.\d+", (KQ / "chay_kho/mo_phong_loai_1.csv").read_text(encoding="utf8"))),
        "test: accuracy (%)": " ".join(pt(v) for v in kq["test_accuracy"]),
        "test trừ CV, Macro-F1": " ".join(so(abs(v)) for v in kq["chenh_macro_f1"]),
        "test: tỷ lệ bỏ sót Popular (%)": " ".join(pt(1 - tt.loc[m, "recall"], n) for m in ("M3", "M9") for n in (0, 1)),
        "test: thời gian học (giây)": " ".join(so(kq.loc[m, "giay_fit"], 1) for m in ("M9", "M12", "M13")),
        "test: M6_10 trước hiệu chỉnh": so(tt.loc["M6_10", "log_loss"]) + " " + so(tt.loc["M6_10", "ece"]),
        "test: cặp khám phá": kh(ab("phan_tich/kham_pha_cap_them.csv", "M3", "M6_10"), "macro_f1", 3) + " " + kh(ab("phan_tich/kham_pha_cap_them.csv", "M2", "M3"), "macro_f1", 3, -1),
        "T1, T2: M9 trừ M12": kh(ab("kiem_thu/t1/hieu_voi_mo_hinh_cuoi.csv", "M12", "M9"), "macro_f1") + " " + kh(ab("kiem_thu/t2/hieu_voi_mo_hinh_cuoi.csv", "M12", "M9"), "macro_f1", 3),
        "T1: M7": so(o("kiem_thu/t1/tong_hop_cua_so.csv", "mo_hinh", "M7", "macro_f1_do_lech_chuan")) + " " + " ".join(so(t1.loc[m, "macro_f1"]) for m in t1.index),
        "T1: số bài, số bài chung với test": ng(t1.loc["M9", "so_bai"]) + " " + ng(len(chung_t1_test())),
        "học mỗi fold": ng(round(ch["so_bai_train"] * 0.8, -2)),
        "chủ đề: lệch xác suất, đoán toàn Unpopular": " ".join(f"{so(abs(r['p_trung_binh_M9'] - r['ty_le_popular']))} {so(abs(r['p_trung_binh_M12'] - r['ty_le_popular']))} {pt(1 - r['ty_le_popular'])}" for _, r in kcd.iterrows()),
        "độ tin: phần sai suy ra (%)": " ".join(pt(1 - v) for v in doc("kiem_thu/test/tu_tin.csv")["do_tu_tin_trung_binh"]),
        "cải tiến: cửa sổ 1": " ".join(f"{so(r['log_loss'])} {pt(r['ty_le_popular_hoc'])} {pt(r['ty_le_popular_cham'])} {pt(r['ty_le_doan_popular'])} {ng(r['so_bai_hoc'])}" for m in ("C0", "C1") for r in [tim("cai_tien/thoi_gian_cua_so.csv", cua_so="1", cau_hinh=m).iloc[0]]),
        "mức phạt: cửa sổ hỏng": " ".join(f"{so(r['roc_auc'])} {so(r['log_loss'])} {pt(r['ty_le_popular_hoc'])} {pt(r['ty_le_popular_cham'])} {ng(r['so_bai_hoc'])}"
                                          for k, c in ((6, "1"), (10, "1"), (10, "2")) for m in ("C0", "C1", "C4") for r in [tim(f"muc_phat_thoi_gian/cua_so_{k}_khoi.csv", cua_so=c, cau_hinh=m).iloc[0]]),
        "cải tiến: trọng số của tiêu đề": so(o("cai_tien/trong_so_C3.csv", "dac_trung", "tu_trong_tieu_de", "trung_binh"), 2),
        "nghiên cứu: xác nhận": " ".join(f"{so(r['hieu'], n, True)} {so(r['ktc_duoi'], n, True)} {so(r['ktc_tren'], n, True)}" for n in (3, 4) for _, r in doc(NC + "xac_nhan_kiem_dinh.csv").iterrows())
        + " " + ng(mot(NC + "xac_nhan_chi_so.csv", "so_bai", cau_hinh="C0", cach="ngau_nhien")) + " " + so(doc(NC + "xac_nhan_kiem_dinh.csv")["p_holm"].min(), 4),
        "nghiên cứu: cửa sổ 1": " ".join(so(mot(NC + "xac_nhan_cua_so.csv", "log_loss", cau_hinh=m, cua_so=1)) for m in ("C0", "TB_3")),
        "nghiên cứu: hằng tháng": " ".join(f"{so(r['log_loss_tru_C0_duoi'], 3, True)} {so(r['log_loss_tru_C0_tren'], 3, True)}" for _, r in tim(NC + "hang_thang_tong_hop.csv", cau_hinh="TB_3").iterrows()),
        "nghiên cứu: tần suất": " ".join(so(mot(NC + "do_ben_tan_suat.csv", "log_loss", so_ngay=d, cau_hinh="TB_3") - mot(NC + "do_ben_tan_suat.csv", "log_loss", so_ngay=d, cau_hinh="C0"), 3, True) for d in (30, 60, 120, 180)),
        "nghiên cứu: xáo nhãn": so(doc(NC + "do_ben_xao_nhan.csv")["auc_trung_binh"].iloc[0]),
        "chọn biến: xác nhận": " ".join(ng(mot(DLN + "kiem_chung_chi_so.csv", "so_bai", cau_hinh="C0", cach=c)) for c in ("ngau_nhien", "hang_thang"))
        + " " + " ".join(so(v, 4) for v in tim(DLN + "kiem_chung_kiem_dinh.csv", b="SEL20_LICH_BO", chi_so="log_loss")["p_holm"]),
        "đường học": " ".join(f"{ng(r['so_bai_hoc'])} {so(r['log_loss'])} {so(r['macro_f1'])}" for m in ("C0", "SEL20_LICH_BO") for _, r in tim(DLN + "duong_hoc.csv", cau_hinh=m).iterrows()),
        "chấm cải tiến": " ".join(so(x) for x in tim(KTC2 + "kiem_dinh.csv", a="M9", chi_so="log_loss")["p_holm"]) + " " + " ".join(so(x, 4) for x in tim(KTC2 + "kiem_dinh.csv", a="M9", chi_so="log_loss")["p_holm"])
        + " " + " ".join(f"{so(r['hieu'])} {so(r['ktc_duoi'])} {so(r['ktc_tren'])} {so(r['p'])}" for _, r in tim(KTC2 + "kiem_dinh.csv", a="M13", b="TB_HX_DP").iterrows()),
        "chưa chắc trên test (%)": " ".join(pt(x, 1) for c in ("ty_le_tra_loi", "dung_moi_bai", "dung_tra_loi") for x in tim(KTC2 + "chua_chac.csv")[c]),
        "vùng gần ngưỡng": " ".join(so(x) for x in tim(DLN + "vung_gan_nguong.csv")["auc_vung"]),
        "bằng chứng (%)": " ".join(pt(x, n) for c in ("ty_le_popular_cao_nhat", "ty_le_popular_thap_nhat") for x in tim(DLN + "bang_chung.csv")[c] for n in (0, 1)),
        "cải tiến theo thời gian": " ".join(so(r[k]) for _, r in tim(KTT + "cua_so.csv", cua_so=1, phan="t1").iterrows() for k in ("log_loss", "macro_f1")),
        "độ trễ": " ".join(f"{ng(r['so_bai'])} {so(r['log_loss'])}" for m in ("C0", "SEL20_LICH_BO") for t in (0, 150, 240) for _, r in tim(DLN + "do_tre.csv", cau_hinh=m, tre=t).iterrows()),
        "ghép biến: kiểm chứng": " ".join(f"{so(abs(r['hieu']))} {so(r['p_holm'])}" for _, r in tim(DLN + "kiem_chung_kiem_dinh_ghep.csv", chi_so="log_loss").iterrows()),
        "chọn biến: 11 biến": so(o(DLN + "bien_duoc_chon.csv", "buoc", 11, "log_loss")),
        "chọn biến: 5 fold": " ".join(so(o(DLN + "phat_trien.csv", "cau_hinh", m, c)) for m in ("C0", "SEL20_LICH_BO", "C0_BN", "SEL20_BN") for c in ("5_fold_log_loss", "6_khoi_log_loss")),
        "chọn biến: độ khó (%)": " ".join(pt(v, n) for v in tim(DLN + "do_kho_theo_shares.csv", tu=1200)["ty_le_dung"] for n in (0, 1)),
        "alpha của M7": ng(khoa_json()["mo_hinh"]["M7"]["alpha"]),
    }


def chung_t1_test():
    """Các dòng CSV được chấm ở cả T1 lẫn tập kiểm tra ngẫu nhiên."""
    d = lambda p: set(pd.read_csv(KQ / f"kiem_thu/{p}/du_doan.csv", usecols=["dong_csv"])["dong_csv"])
    return d("t1") & d("test")


def ti_so_goi():
    b = doc("hieu_chinh/o1_day_du.csv").pivot(index="ham_muc_tieu", columns="phuong_phap", values="tong_so_lan_goi")
    return " ".join(so(v, 1) for p in ("Golden Section", "Brent") for r in [b["Lưới nhiều tầng"] / b[p]] for v in (r.min(), r.max()))


SO_THAP_PHAN = re.compile(r"(?<![\d.,])\d+(?:\.\d{3})*,\d+(?!\d)")
SO_NGHIN = re.compile(r"(?<![\d.,/])\d{1,3}(?:\.\d{3})+(?![\d,])")
SO_CO_DAU = re.compile(r"(?<![\w\-−+)}–])([+−-])(\d+(?:\.\d{3})*,\d+)(?!\d)")


def loi_van(s):
    s = re.sub(r"(?<!\\)%.*", "", s)
    s = re.sub(r"\\begin\{(verbatim|tikzpicture)\}.*?\\end\{\1\}", " ", s, flags=re.S)
    s = re.sub(r"\\(?:hinh(?:ve)?|includegraphics)(?:\[[^\]]*\])?\{[^}]*\}", " ", s)
    s = re.sub(r"\\(?:url|label|ref|cite|vspace|input|bangso|texttt)\*?\{[^}]*\}", " ", s)
    return s.replace("{,}", ",")


def cac_so(s):
    s = loi_van(s)
    return set(SO_THAP_PHAN.findall(s)) | set(SO_NGHIN.findall(s))


def cac_so_co_dau(s):
    return {("−" if d == "-" else d) + x for d, x in SO_CO_DAU.findall(loi_van(s))}


def kiem(b):
    loi, co = [], {p.stem for p in (DAY / "bang").glob("*.tex")}
    loi += [f"thiếu bang/{k}.tex" for k in b.keys() - co] + [f"thừa bang/{k}.tex" for k in co - b.keys()]
    loi += [f"bang/{k}.tex khác bản sinh từ CSV" for k in b.keys() & co if (DAY / "bang" / f"{k}.tex").read_text(encoding="utf8") != b[k]]
    chuong = {p.name: p.read_text(encoding="utf8") for p in sorted((DAY / "chuong").glob("*.tex"))}
    nap = [k for s in chuong.values() for k in re.findall(r"\\bangso\{([^}]*)\}", s)]
    loi += [f"bảng {k} được nạp {nap.count(k)} lần" for k in sorted(b.keys() | set(nap)) if nap.count(k) != 1 or k not in b]
    nguon = set().union(*HANG_SO.values())
    for s in (*b.values(), *so_loi_van().values()):
        nguon |= cac_so(s) | cac_so_co_dau(s)
    for ten, s in chuong.items():
        if ten != "90_tai_lieu.tex":
            la = cac_so(s) - nguon
            loi += [f"{ten}: số {x} không có trong nguồn" for x in sorted(la)]
            loi += [f"{ten}: {x} không có trong nguồn với dấu này" for x in sorted(cac_so_co_dau(s) - nguon) if x[1:] not in la]
    trich = [k.strip() for s in chuong.values() for g in re.findall(r"\\cite\{([^}]*)\}", s) for k in g.split(",")]
    muc = re.findall(r"\\bibitem\{([^}]*)\}", chuong["90_tai_lieu.tex"])
    if list(dict.fromkeys(trich)) != muc:
        loi.append(f"danh mục tài liệu không theo thứ tự trích dẫn hoặc thừa, thiếu; thứ tự đúng: {list(dict.fromkeys(trich))}")
    nhan = {x for s in chuong.values() for x in re.findall(r"\\label\{([^}]*)\}", s)}
    return loi + [f"{ten}: tham chiếu {x} không có nhãn" for ten, s in chuong.items() for x in re.findall(r"\\ref\{([^}]*)\}", s) if x not in nhan]


def ma_bam_nguon():
    """Mã băm của mọi file tạo nên PDF. File chữ quy về xuống dòng LF, vì git trên Windows có thể đổi."""
    tex = [DAY / "bao_cao.tex", DAY / "thong_tin.tex", *sorted((DAY / "chuong").glob("*.tex")), *sorted((DAY / "bang").glob("*.tex"))]
    chu = "\n".join(p.read_text(encoding="utf8") for p in tex)
    hinh = {("results/" + x): KQ / x for x in re.findall(r"\\hinh(?:\[[^\]]*\])?\{([^}#]*)\}", chu)} | {("hinh/" + x): DAY / "hinh" / x for x in re.findall(r"\\hinhve(?:\[[^\]]*\])?\{([^}#]*)\}", chu)}
    bam = lambda x: hashlib.sha256(x).hexdigest()[:16]
    return {p.relative_to(DAY).as_posix(): bam(p.read_bytes().replace(b"\r\n", b"\n")) for p in tex} | {k: bam(p.read_bytes()) for k, p in sorted(hinh.items())}


def kiem_pdf():
    f, pdf = DAY / "bao_cao.nguon.json", DAY / "bao_cao.pdf"
    if not f.exists() or not pdf.exists():
        return ["thiếu bao_cao.pdf hoặc bao_cao.nguon.json"]
    cu, moi = json.loads(f.read_text(encoding="utf8")), ma_bam_nguon()
    loi = [f"bao_cao.pdf cũ hơn nguồn: {k}" for k in sorted(moi.keys() | cu["nguon"].keys()) if moi.get(k) != cu["nguon"].get(k)]
    return loi + ([] if hashlib.sha256(pdf.read_bytes()).hexdigest() == cu["pdf_sha256"] else ["bao_cao.pdf không phải bản đã ghi mã băm"])


def main():
    sys.stdout.reconfigure(encoding="utf8")
    if "--ghi-ma-bam" in sys.argv[1:]:
        x = {"nguon": ma_bam_nguon(), "pdf_sha256": hashlib.sha256((DAY / "bao_cao.pdf").read_bytes()).hexdigest()}
        (DAY / "bao_cao.nguon.json").write_text(json.dumps(x, ensure_ascii=False, indent=1) + "\n", encoding="utf8", newline="\n")
        print(f"đã ghi mã băm của {len(x['nguon'])} file nguồn")
        return 0
    b = {k: f() for k, f in BANG.items()}
    if "--kiem" in sys.argv[1:]:
        loi = kiem(b) + kiem_pdf()
        print("\n".join(loi) if loi else f"ĐẠT: {len(b)} bảng trùng CSV; mọi số thập phân và số có phân nhóm trong lời văn có trong nguồn, đúng dấu; tài liệu và tham chiếu khớp; PDF đúng với nguồn")
        return 1 if loi else 0
    (DAY / "bang").mkdir(exist_ok=True)
    for k, s in b.items():
        (DAY / "bang" / f"{k}.tex").write_text(s, encoding="utf8", newline="\n")
    print(f"đã ghi {len(b)} bảng")
    return 0


if __name__ == "__main__":
    sys.exit(main())
