"""Phân tích sau khi chấm: bảng của đề cương 5.4, đường cong, sáu cặp so sánh, phân tích lỗi, độ bền (ngày 22).

Chỉ đọc file: dự đoán và chỉ số trong results/kiem_thu/, kết quả CV trong các thư mục results/ khác, cấu hình
khóa. Không học lại mô hình, không đọc dữ liệu gốc, không chọn gì. Viết xong trước khi khóa để cách trình bày
không bị ảnh hưởng bởi kết quả. Mô hình đưa vào hình là danh sách phan_tich_loi trong cấu hình khóa.

Chạy: docker compose run --rm lab python src/run_analysis.py   (sau khi chấm đủ ba phần)
Thử trên kết quả chạy khô: thêm --chay-kho <thư mục đã dùng cho run_final.py --chay-kho --thu-muc>
Sinh: results/phan_tich/, hoặc <thư mục>/phan_tich/ khi thử
"""

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
from scipy.stats import binomtest
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score, roc_curve

from calibration import log_p_tu_log_odds
from data import GOC_REPO, ghi_csv
from eda import CHU, MAU, NGAY, plt, so_vn
from locked_config import TEN_KHOA
from run_calibration import bang_reliability, ve_reliability
from run_final import THU_TU, NhatKy, sha256_file
from run_optimization import luu_hinh

KET_QUA = GOC_REPO / "results"
TEN = {"M9": "M9 (mô hình cuối)", "M3": "M3 (Gaussian NB)", "M12": "M12 (Logistic)", "M13": "M13 (Random Forest)",
       "M7": "M7 (alpha tối ưu)", "M6_10": "M6, 10 khoảng", "M9_05": "M9 ở ngưỡng 0,5"}
NET = [(MAU[1], "-", 2), (MAU[0], "--", 1.5), (CHU, "-.", 1.3), ("#777777", ":", 1.8)]
CHI_SO_CV = ["log_loss", "macro_f1", "roc_auc", "ece"]
HANG_DO_BEN = ["M1", "M3", "M6", "M7", "M10", "M12"]  # sáu dòng của bảng độ bền trong đề cương


# ---------- Đọc ----------
def doc_cham(goc, hau_to=""):
    """{phần: {tên file: bảng}} của ba phần. Dừng nếu phần nào chưa chấm xong hoặc file dự đoán đã bị sửa."""
    nk, ra = NhatKy(goc / "nhat_ky_chay.jsonl"), {}
    for phan in THU_TU:
        if not nk.co(phan, "xong"):
            raise SystemExit(f"Phần {phan!r} chưa chấm xong trong {goc}")
        thu_muc = goc / f"{phan}{hau_to}"
        ghi = [d for d in nk.doc(phan) if d["su_kien"] == "da_ghi_du_doan"][-1]
        if sha256_file(thu_muc / "du_doan.csv") != ghi["sha256"]:
            raise SystemExit(f"{thu_muc / 'du_doan.csv'} khác SHA-256 trong nhật ký")
        ra[phan] = {f.name: pd.read_csv(f) for f in thu_muc.glob("*.csv")}
    return ra


def nguon_cv(ch):
    """{mã trong cấu hình khóa: (file chi_so_fold, mã trong file)}; số khoảng và k lấy từ cấu hình khóa."""
    m = ch["mo_hinh"]
    ra = {ma: ("m0/chi_so_fold.csv", ma) for ma in ("M0", "M0b")}
    ra |= {ma: ("gaussian/chi_so_fold.csv", ma) for ma in ("M1", "M1b", "M2", "M3")}
    ra |= {ma: ("toi_uu/chi_so_fold.csv", ma) for ma in ("M4", "M7", "M7_10")}
    ra |= {ma: ("categorical/chi_so_fold.csv", f"{ma[:2]}_{m[ma]['so_khoang']}") for ma in ("M5", "M6", "M6_10")}
    ra |= {"M8": ("bo_tro/m8_chi_so_fold.csv", f"M8_{m['M8']['chon_bien']['cach']}_{m['M8']['chon_bien']['k']}")}
    ra |= {ma: ("hieu_chinh/chi_so_fold.csv", ma) for ma in ("M10", "M10b", "M10_10", "M10b_10")}
    ra |= {ma: ("mo_rong/chi_so_fold.csv", ma) for ma in ("M10c", "M10c_10")}
    return ra | {ma: ("doi_chung/chi_so_fold.csv", ma) for ma in ("M11", "M12", "M13")}


def bang_cv(ch):
    """Trung bình 5 fold của mọi mô hình. M9 lấy từ nested CV, vì ngưỡng và cấu hình của nó được chọn trên train."""
    dong = {}
    for ma, (f, ten) in nguon_cv(ch).items():
        b = pd.read_csv(KET_QUA / f)
        b = b[b["cau_hinh"] == ten]
        if len(b) != 5:
            raise ValueError(f"{f} không có đủ 5 fold của {ten}")
        dong[ma] = b[CHI_SO_CV].mean()
    n = pd.read_csv(KET_QUA / "nested" / "nested_fold.csv")
    for ma, cot in (("M9", "macro_f1_ngoai_tai_tau"), ("M9_05", "macro_f1_ngoai_tai_0.5")):
        dong[ma] = n.rename(columns={cot: "macro_f1"})[CHI_SO_CV].mean()
    return pd.DataFrame(dong).T


# ---------- Bảng ----------
def bang_ket_qua(ch, test):
    """Bảng chính của đề cương 5.4: CV cạnh test, kèm khoảng tin cậy và thời gian học trên toàn train (một lần đo)."""
    cv = bang_cv(ch).add_prefix("cv_")
    t = test["chi_so.csv"].set_index("mo_hinh")
    t = t[["log_loss", "accuracy", "macro_f1", "macro_f1_duoi", "macro_f1_tren", "roc_auc", "brier", "ece"]].add_prefix("test_")
    fit = test["mo_ta_va_thoi_gian.csv"].set_index("mo_hinh")["giay_fit"]
    ra = cv.join(t, how="outer").join(fit).loc[list(ch["mo_hinh"])]
    ra["chenh_macro_f1"] = ra["test_macro_f1"] - ra["cv_macro_f1"]
    return ra.rename_axis("mo_hinh").reset_index()


def bang_do_ben(ch, cham):
    """Macro-F1 ở CV ngẫu nhiên, T1 (gộp), T2, khi bỏ 12 biến nghi ngờ (A2); hạng trong sáu mô hình của đề cương.

    Mô hình cuối là dòng thêm, không xếp hạng. Cột A2 của nó ở ngưỡng 0,5 vì A2 không chọn lại ngưỡng.
    """
    cuoi, a2 = ch["mo_hinh_cuoi"]["ma"], pd.read_csv(KET_QUA / "bo_tro" / "a2_tong_hop.csv").set_index("cau_hinh")["macro_f1"]
    ten_a2 = {m: m for m in HANG_DO_BEN} | {cuoi: ch["mo_hinh_cuoi"]["nen"]}
    b = pd.DataFrame({"cv": bang_cv(ch)["macro_f1"], **{p: cham[p]["chi_so.csv"].set_index("mo_hinh")["macro_f1"] for p in ("t1", "t2")},
                      "a2": pd.Series({m: a2.get(f"{t}-12", np.nan) for m, t in ten_a2.items()})}).loc[[*HANG_DO_BEN, cuoi]]
    # M6 và M10 cùng nhãn nên cùng Macro-F1; làm tròn trước khi xếp để sai số bit cuối không tách chúng ra
    hang = b.loc[HANG_DO_BEN].round(6).rank(ascending=False, method="min")
    ra = b.add_prefix("macro_f1_").join(hang.add_prefix("hang_"))
    khac = hang.ne(hang["cv"], axis=0).any(axis=1)
    ra["thu_hang_thay_doi"] = khac.map({True: "có", False: "không"})
    return ra.rename_axis("mo_hinh").reset_index()


def them_ktc_accuracy(b):
    """Khoảng tin cậy Wilson 95% của accuracy từng nhóm bài."""
    kt = [binomtest(round(r.accuracy * r.so_bai), int(r.so_bai)).proportion_ci(method="wilson") for r in b.itertuples()]
    return b.assign(accuracy_duoi=[k.low for k in kt], accuracy_tren=[k.high for k in kt])


def bang_duong_cong(d, ds):
    p = {m: d[f"z_{m}"] for m in ds}
    return pd.DataFrame([{"mo_hinh": m, "roc_auc": roc_auc_score(d["y"], z), "average_precision": average_precision_score(d["y"], z),
                          "ty_le_popular": d["y"].mean()} for m, z in p.items()])


# ---------- Hình ----------
def ten_dep(ma):
    return TEN.get(ma, ma)


def ten_ngan(ma):
    return TEN[ma] if ma in ("M6_10", "M9_05") else ma


def ve_ma_tran(cs, ds):
    """Ma trận nhầm lẫn: số bài và tỷ lệ trong từng lớp thật; màu theo tỷ lệ."""
    hinh, truc = plt.subplots(1, len(ds), figsize=(2.5 * len(ds), 2.9), layout="constrained", sharey=True)
    for ax, ma in zip(np.atleast_1d(truc), ds):
        r = cs.set_index("mo_hinh").loc[ma]
        m = np.array([[r["tn"], r["fp"]], [r["fn"], r["tp"]]])
        tl = m / m.sum(axis=1, keepdims=True)
        ax.imshow(tl, cmap="Blues", vmin=0, vmax=1)
        for i in range(2):
            for j in range(2):
                ax.text(j, i, f"{so_vn(m[i, j])}\n{so_vn(tl[i, j] * 100, 1)}%", ha="center", va="center",
                        color="white" if tl[i, j] > 0.55 else CHU)
        ax.set_title(ten_dep(ma), fontsize=9)
        ax.set_xticks([0, 1], ["Unpopular", "Popular"])
        ax.set_yticks([0, 1], ["Unpopular", "Popular"], rotation=90, va="center")
        ax.set_xlabel("Nhãn dự đoán")
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0)
    np.atleast_1d(truc)[0].set_ylabel("Nhãn thật")
    return hinh


def ve_duong_cong(d, ds, bang):
    """ROC (trái) và Precision-Recall (phải). Dấu tròn: điểm làm việc của mô hình ở ngưỡng đã khóa."""
    hinh, (tr, ph) = plt.subplots(1, 2, figsize=(9, 4.4), layout="constrained")
    y, b = d["y"].to_numpy(), bang.set_index("mo_hinh")
    for ma, (mau, net, day) in zip(ds, NET):
        z, nhan = d[f"z_{ma}"], d[f"nhan_{ma}"].to_numpy()
        fpr, tpr, _ = roc_curve(y, z)
        pre, rec, _ = precision_recall_curve(y, z)
        pre, rec = pre[rec >= 0.01], rec[rec >= 0.01]  # dưới 1% recall chỉ có vài chục bài, precision nhảy giữa 0 và 1
        tr.plot(fpr, tpr, net, color=mau, linewidth=day, label=f"{ten_dep(ma)}: {so_vn(b.loc[ma, 'roc_auc'], 3)}")
        ph.plot(rec, pre, net, color=mau, linewidth=day, label=f"{ten_dep(ma)}: {so_vn(b.loc[ma, 'average_precision'], 3)}")
        t = nhan[y == 1].mean()
        for ax, diem in ((tr, (nhan[y == 0].mean(), t)), (ph, (t, y[nhan == 1].mean()))):
            ax.plot(*diem, "o", color=mau, markeredgecolor="white", markersize=7)
    tr.plot([0, 1], [0, 1], color="#bbbbbb", linewidth=1)
    ph.axhline(y.mean(), color="#bbbbbb", linewidth=1)
    tr.set(xlabel="Tỷ lệ dương tính giả", ylabel="Tỷ lệ dương tính thật", xlim=(0, 1), ylim=(0, 1))
    ph.set(xlabel="Recall", ylabel="Precision", xlim=(0, 1), ylim=(0.4, 1))
    for ax, tieu_de, cho in ((tr, "ROC-AUC", "lower right"), (ph, "Average precision", "upper right")):
        ax.grid()
        ax.legend(title=tieu_de, loc=cho, frameon=True, facecolor="white", edgecolor="none", fontsize=8)
        ax.xaxis.set_major_formatter(lambda v, _: so_vn(v, 1))
        ax.yaxis.set_major_formatter(lambda v, _: so_vn(v, 1))
    return hinh


def ve_sau_cap(k):
    """Hiệu b - a của sáu cặp với khoảng tin cậy bootstrap; mỗi chỉ số một ô vì khác thang đo."""
    nhom = [("macro_f1", "Hiệu Macro-F1 (dương: mô hình sau tốt hơn)"), ("log_loss", "Hiệu Log Loss (âm: mô hình sau tốt hơn)")]
    co = [(k[k["chi_so"] == c].reset_index(drop=True), t) for c, t in nhom]
    hinh, truc = plt.subplots(2, 1, figsize=(7.5, 4.6), layout="constrained", height_ratios=[max(len(c), 1) for c, _ in co])
    for ax, (c, ten) in zip(truc, co):
        for i, r in c.iterrows():
            ax.errorbar(r["hieu_b_tru_a"], i, xerr=[[r["hieu_b_tru_a"] - r["ktc95_duoi"]], [r["ktc95_tren"] - r["hieu_b_tru_a"]]],
                        fmt="o", color=MAU[1], markerfacecolor=MAU[1] if r["bac_bo"] else "white", ecolor=CHU, elinewidth=1,
                        capsize=3, markersize=7)
        ax.axvline(0, color=CHU, linewidth=1)
        p = ["p < 0,001" if v < 1e-3 else f"p = {so_vn(v, 3) if v < 1 else 1}" for v in c["p_holm"]]
        ax.set_yticks(range(len(c)), [f"{ten_ngan(r.a)} → {ten_ngan(r.b)}\n{t}" for r, t in zip(c.itertuples(), p)])
        ax.set(xlabel=ten, ylim=(len(c) - 0.5, -0.5))
        ax.xaxis.set_major_formatter(lambda v, _: so_vn(v, 3))
        ax.grid(axis="x")
    hinh.suptitle("p đã hiệu chỉnh Holm; điểm đặc: p ≤ 0,05. Thanh: khoảng tin cậy bootstrap 95%, không hiệu chỉnh.", fontsize=8)
    return hinh


def ve_loi(b, ma):
    """Accuracy từng nhóm (trên) và tỷ lệ Popular thật so với tỷ lệ mô hình đoán Popular (dưới)."""
    b = b[b["mo_hinh"] == ma]
    nhom = [("chu_de", "Chủ đề"), ("ngay_dang", "Ngày đăng"), ("vung_shares", "Số lượt chia sẻ")]
    phan = [b[b["nhom"] == n] for n, _ in nhom]
    phan[0] = phan[0].sort_values("accuracy")
    phan[1] = phan[1].set_index("gia_tri").reindex([v for v in NGAY.values() if v in set(phan[1]["gia_tri"])]).reset_index()
    hinh, truc = plt.subplots(2, 3, figsize=(10.5, 5.8), layout="constrained", sharex="col", sharey="row",
                              width_ratios=[len(p) + 0.5 for p in phan])
    for (tren, duoi), p, (_, ten) in zip(truc.T, phan, nhom):
        x, a = np.arange(len(p)), p["accuracy"] * 100
        tren.errorbar(x, a, [a - p["accuracy_duoi"] * 100, p["accuracy_tren"] * 100 - a], fmt="o", color=MAU[1], ecolor=CHU,
                      elinewidth=1, capsize=3, label="Accuracy, khoảng tin cậy 95%")
        duoi.plot(x, p["ty_le_popular"] * 100, "s", color=MAU[0], markersize=7, label="Tỷ lệ Popular thật")
        duoi.plot(x, p["ty_le_doan_popular"] * 100, "D", color=CHU, markersize=5, label="Tỷ lệ mô hình đoán Popular")
        duoi.set_xticks(x, [f"{str(t).replace('1200-1600', '1.200–1.600')} (n={so_vn(n)})" for t, n in zip(p["gia_tri"], p["so_bai"])],
                        rotation=40, ha="right", rotation_mode="anchor")
        duoi.set_xlim(-0.6, len(p) - 0.4)
        tren.set_title(ten, fontsize=9)
        for ax in (tren, duoi):
            ax.grid(axis="y")
    truc[0, 0].set_ylabel("Accuracy (%)")
    truc[1, 0].set_ylabel("Tỷ lệ bài (%)")
    h = [ax.get_legend_handles_labels() for ax in truc[:, 0]]
    hinh.legend(h[0][0] + h[1][0], h[0][1] + h[1][1], loc="outside upper center", ncols=3, frameon=False)
    return hinh


def ve_t1(cs, ds):
    """Macro-F1 từng cửa sổ của T1."""
    hinh, ax = plt.subplots(figsize=(6.5, 3.8), layout="constrained")
    for ma, (mau, net, day) in zip(ds, NET):
        c = cs[cs["mo_hinh"] == ma]
        ax.plot(c["cua_so"], c["macro_f1"], net, marker="o", color=mau, linewidth=day, markersize=5, label=ten_dep(ma))
    ax.set_xticks(sorted(cs["cua_so"].unique()), [f"{k}\n(khối {k + 1})" for k in sorted(cs["cua_so"].unique())])
    ax.set(xlabel="Cửa sổ (khối được chấm), từ cũ đến mới", ylabel="Macro-F1")
    ax.yaxis.set_major_formatter(lambda v, _: so_vn(v, 2))
    ax.grid(axis="y")
    hinh.legend(loc="outside upper center", ncols=4, frameon=False)
    return hinh


# ---------- Chạy ----------
def phan_tich(ch, cham):
    """({tên file: bảng}, {tên hình: hình}) từ kết quả đã đọc."""
    test, ds, cuoi = cham["test"], ch["phan_tich_loi"]["mo_hinh"], ch["mo_hinh_cuoi"]["ma"]
    d = test["du_doan.csv"]
    cong, loi = bang_duong_cong(d, ds), them_ktc_accuracy(test["phan_tich_loi.csv"])
    # Thêm mô hình nền chưa hiệu chỉnh để thấy tác dụng của Temperature Scaling
    ten_rel = {cuoi: ten_dep(cuoi), ch["mo_hinh_cuoi"]["nen"]: "Mô hình cuối, chưa hiệu chỉnh"} | {m: ten_dep(m) for m in ds if m != cuoi}
    rel = bang_reliability({m: SimpleNamespace(du_doan=pd.DataFrame({"y": d["y"], "p_popular": np.exp(log_p_tu_log_odds(d[f"z_{m}"])[:, 1])}))
                            for m in ten_rel})
    bang = {"ket_qua_chinh.csv": bang_ket_qua(ch, test), "do_ben.csv": bang_do_ben(ch, cham), "duong_cong.csv": cong,
            "loi_theo_nhom.csv": loi, "reliability.csv": rel}
    # Random Forest không chạy ở T1; M7 thay vào vì alpha tối ưu nhạy với cỡ phần học
    ds_t1 = [m for m in ("M9", "M3", "M12", "M7") if m in set(cham["t1"]["chi_so_cua_so.csv"]["mo_hinh"])]
    hinh = {"ma_tran_nham_lan": ve_ma_tran(test["chi_so.csv"], ds), "roc_precision_recall": ve_duong_cong(d, ds, cong),
            "reliability": ve_reliability(rel, ten_rel), "sau_cap": ve_sau_cap(test["kiem_dinh.csv"]),
            "loi_theo_nhom": ve_loi(loi, cuoi), "t1_theo_cua_so": ve_t1(cham["t1"]["chi_so_cua_so.csv"], ds_t1)}
    return bang, hinh


def main(argv=None):
    p = argparse.ArgumentParser(description="Phân tích kết quả đã chấm")
    p.add_argument("--chay-kho", type=Path, metavar="THƯ_MỤC", help="thử trên kết quả chạy khô")
    kho = p.parse_args(argv).chay_kho
    if kho:
        ch, cham, ra = json.loads((KET_QUA / "chay_kho" / "khoa_nhap.json").read_text(encoding="utf-8")), doc_cham(kho, "_gia"), kho / "phan_tich"
    else:
        ch = json.loads((GOC_REPO / "configs" / TEN_KHOA).read_text(encoding="utf-8"))
        cham, ra = doc_cham(KET_QUA / "kiem_thu"), KET_QUA / "phan_tich"
    bang, hinh = phan_tich(ch, cham)
    ra.mkdir(parents=True, exist_ok=True)
    for ten, b in bang.items():
        ghi_csv((b.assign(ghi_chu="CHẠY KHÔ") if kho else b).round(6), ra / ten)
        print(f"--- {ten}\n{b.round(4).to_string(index=False)}")
    if kho:
        for h in hinh.values():
            h.text(0.5, 0.5, "CHẠY KHÔ", fontsize=40, color="#bb0000", alpha=0.15, ha="center", va="center", rotation=20)
    luu_hinh(ra, hinh)


if __name__ == "__main__":
    main()
