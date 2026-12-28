"""Khám phá dữ liệu (đề cương 3.3). CHỈ dùng 31.714 bài train.

Kết quả ở đây chỉ để mô tả, không dùng để chọn đặc trưng theo nhãn hay chọn tham số.
Mỗi hình .png có một bảng .csv cùng tên chứa đúng số liệu đã vẽ.

Chạy: docker compose run --rm lab python src/eda.py
Sinh: results/eda/
"""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import binomtest

from data import GOC_REPO, NGUONG_PHO_BIEN, TU_DIEN, ghi_csv
from split import MOC_THOI_GIAN, NGAY_THU_THAP, doc_mo_ta_train, doc_phan

THU_MUC_KET_QUA = GOC_REPO / "results" / "eda"
NGUONG_TUONG_QUAN = 0.7
PHAN_VI_CHAN = (0.01, 0.99)

CHU_DE = {
    "data_channel_is_lifestyle": "Đời sống", "data_channel_is_entertainment": "Giải trí",
    "data_channel_is_bus": "Kinh doanh", "data_channel_is_socmed": "Mạng xã hội",
    "data_channel_is_tech": "Công nghệ", "data_channel_is_world": "Thế giới"}
NGAY = {
    "weekday_is_monday": "Thứ Hai", "weekday_is_tuesday": "Thứ Ba",
    "weekday_is_wednesday": "Thứ Tư", "weekday_is_thursday": "Thứ Năm",
    "weekday_is_friday": "Thứ Sáu", "weekday_is_saturday": "Thứ Bảy",
    "weekday_is_sunday": "Chủ nhật"}
# Đặc trưng vẽ boxplot: đại diện từng nhóm biến số, chọn theo ý nghĩa, không theo nhãn.
# True: biến đếm hoặc lượt chia sẻ, trục vẽ theo log1p.
BIEN_BOXPLOT = {
    "n_tokens_title": False, "n_tokens_content": True, "num_hrefs": True, "num_imgs": True,
    "num_videos": True, "kw_avg_avg": True, "kw_max_avg": True, "self_reference_avg_sharess": True,
    "LDA_02": False, "global_subjectivity": False, "global_sentiment_polarity": False,
    "rate_negative_words": False}

# Hai màu khác cả sắc lẫn độ sáng; hình nào có hai lớp còn phân biệt bằng nét gạch hoặc ký hiệu.
MAU = {0: "#f47230", 1: "#257de0"}
TEN_LOP = {0: "Unpopular", 1: "Popular"}
CHU = "#191919"
plt.rcParams.update({
    "font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "axes.axisbelow": True,
    "grid.color": "#dddddd", "grid.linewidth": 0.6, "hatch.linewidth": 0.6})


# ---------- Bảng số liệu ----------
def bang_hist_shares(shares, so_khoang=60):
    """Số bài theo khoảng đều trên thang log10. 1.400 là một biên khoảng để vạch chia đúng cột."""
    log = np.log10(shares)
    moc = np.log10(NGUONG_PHO_BIEN)
    rong = (log.max() - log.min()) / so_khoang
    duoi = int(np.ceil((moc - log.min()) / rong))
    tren = int(np.floor((log.max() - moc) / rong)) + 1
    bien = 10 ** (moc + rong * np.arange(-duoi, tren + 1))
    bien[duoi] = NGUONG_PHO_BIEN
    dem, _ = np.histogram(shares, bins=bien)
    return pd.DataFrame({"tu": bien[:-1].round(4), "den": bien[1:].round(4), "so_bai": dem})


def ty_le_popular(nhom, y, thu_tu=None):
    """Số bài, tỷ lệ Popular và khoảng tin cậy Wilson 95% của từng nhóm."""
    b = y.groupby(nhom, sort=True).agg(so_bai="size", so_popular="sum")
    b = b.reindex(thu_tu) if thu_tu else b
    ktc = [binomtest(int(p), int(n)).proportion_ci(method="wilson")
           for p, n in zip(b["so_popular"], b["so_bai"])]
    b["ty_le_popular"] = b["so_popular"] / b["so_bai"]
    b["ktc95_duoi"], b["ktc95_tren"] = [k.low for k in ktc], [k.high for k in ktc]
    return b.round(4).rename_axis("nhom").reset_index()


def gop_one_hot(X, ten, khac=None):
    """Chuỗi tên nhóm từ các cột 0/1 loại trừ nhau; hàng toàn 0 nhận nhãn `khac`."""
    con = X[list(ten)]
    if not con.isin([0, 1]).all(axis=None) or (con.sum(axis=1) > 1).any():
        raise ValueError("Các cột không loại trừ nhau")
    nhan = con.idxmax(axis=1).map(ten)
    trong = con.sum(axis=1) == 0
    if trong.any() and khac is None:
        raise ValueError("Có hàng không thuộc nhóm nào")
    return nhan.mask(trong, khac)


def bang_boxplot(X, y):
    """Các mốc của boxplot theo lớp; râu là giá trị xa nhất còn trong 1,5 lần IQR."""
    dong = []
    for bien, thang_log in BIEN_BOXPLOT.items():
        for lop in (0, 1):
            x = X.loc[y == lop, bien]
            v = np.log1p(x) if thang_log else x
            q1, tv, q3 = v.quantile([0.25, 0.5, 0.75])
            trong = v[(v >= q1 - 1.5 * (q3 - q1)) & (v <= q3 + 1.5 * (q3 - q1))]
            dong.append({"bien": bien, "lop": TEN_LOP[lop], "thang": "log1p" if thang_log else "gốc",
                         "rau_duoi": trong.min(), "q1": q1, "trung_vi": tv, "q3": q3,
                         "rau_tren": trong.max(), "so_bai_ngoai_rau": len(v) - len(trong)})
    return pd.DataFrame(dong).round(4)


def chan_phan_vi(X):
    """Kéo giá trị ngoài phân vị 1% và 99% về hai mốc này. Chỉ dùng trong EDA để xem tương quan
    có do vài giá trị cực lớn tạo ra không; KHÔNG thuộc tiền xử lý của mô hình.

    Biến 0/1 giữ nguyên: chặn sẽ biến một nhóm hiếm (dưới 1%) thành hằng số.
    """
    so = [c for c in X if not X[c].isin([0, 1]).all()]
    ra = X.copy()
    ra[so] = X[so].clip(X[so].quantile(PHAN_VI_CHAN[0]), X[so].quantile(PHAN_VI_CHAN[1]), axis=1)
    return ra


def cap_tuong_quan(X, y):
    """Mọi cặp có |r| Pearson > 0,7 trước HOẶC sau khi chặn phân vị, kèm r trong từng lớp."""
    r = {"r": X.corr(), "r_sau_chan": chan_phan_vi(X).corr(),
         "r_unpopular": X[y == 0].corr(), "r_popular": X[y == 1].corr()}
    i, j = np.triu_indices(X.shape[1], 1)
    b = pd.DataFrame({"bien_1": X.columns[i], "bien_2": X.columns[j]}
                     | {ten: m.to_numpy()[i, j] for ten, m in r.items()})
    b = b[(b["r"].abs() > NGUONG_TUONG_QUAN) | (b["r_sau_chan"].abs() > NGUONG_TUONG_QUAN)]
    return b.sort_values("r", key=lambda c: -c.abs()).round(4)


def bang_do_lech(X, y):
    """Độ lệch (skewness, có hiệu chỉnh cỡ mẫu) của 58 biến trên train và trong từng lớp."""
    return pd.DataFrame({
        "nhom": [TU_DIEN[c][0] for c in X], "chung": X.skew(),
        "unpopular": X[y == 0].skew(), "popular": X[y == 1].skew(),
    }).round(4).rename_axis("bien").reset_index()


def bang_cau_truc(X, y, mo_ta, do_lech):
    """Các số đếm và ràng buộc cấu trúc giữa các biến, trên train."""
    chu_de, ngay = X[list(CHU_DE)].sum(axis=1), X[list(NGAY)].sum(axis=1)
    lda = X.filter(regex="^LDA_").sum(axis=1)
    cuoi_tuan = X["weekday_is_saturday"] + X["weekday_is_sunday"]
    dong = {
        "so_bai": len(X),
        "shares_trung_vi": mo_ta["shares"].median(),
        "shares_trung_binh": round(mo_ta["shares"].mean(), 2),
        "so_bai_dung_1400_shares": int((mo_ta["shares"] == NGUONG_PHO_BIEN).sum()),
        "so_bien_do_lech_tuyet_doi_tren_1": int((do_lech["chung"].abs() > 1).sum()),
        "so_bien_do_lech_tuyet_doi_tren_1_unpopular": int((do_lech["unpopular"].abs() > 1).sum()),
        "so_bien_do_lech_tuyet_doi_tren_1_popular": int((do_lech["popular"].abs() > 1).sum()),
        "so_bai_khong_noi_dung": int((X["n_tokens_content"] == 0).sum()),
        "so_bai_khong_chu_de": int((chu_de == 0).sum()),
        "so_bai_nhieu_hon_mot_chu_de": int((chu_de > 1).sum()),
        "so_bai_dung_mot_ngay_dang": int((ngay == 1).sum()),
        "so_bai_is_weekend_khac_t7_cn": int((X["is_weekend"] != cuoi_tuan).sum()),
        "tong_lda_lech_1_lon_nhat": f"{(lda - 1).abs().max():.1e}",
    }
    for ten, chon in (("cu", mo_ta["timedelta"] > MOC_THOI_GIAN),
                      ("moi", mo_ta["timedelta"] <= MOC_THOI_GIAN)):
        dong[f"so_bai_{ten}_trong_train"] = int(chon.sum())
        dong[f"ty_le_popular_{ten}_trong_train"] = round(y[chon].mean(), 4)
    return pd.DataFrame({"chi_tieu": list(dong), "gia_tri": [str(v) for v in dong.values()]})


def bang_ket_qua(X, y, mo_ta):
    """{tên bảng: DataFrame}, mọi số liệu của report/04."""
    thang = (NGAY_THU_THAP - pd.to_timedelta(mo_ta["timedelta"], unit="D")).dt.strftime("%Y-%m")
    do_lech = bang_do_lech(X, y)
    return {
        "hist_shares": bang_hist_shares(mo_ta["shares"]),
        "boxplot": bang_boxplot(X, y),
        "popular_theo_chu_de": ty_le_popular(gop_one_hot(X, CHU_DE, "Khác"), y)
        .sort_values("ty_le_popular", ascending=False),
        "popular_theo_ngay": ty_le_popular(gop_one_hot(X, NGAY), y, list(NGAY.values())),
        "popular_theo_thang": ty_le_popular(thang, y),
        "tuong_quan": X.corr().round(4).rename_axis("bien").reset_index(),
        "tuong_quan_sau_chan": chan_phan_vi(X).corr().round(4).rename_axis("bien").reset_index(),
        "cap_tuong_quan": cap_tuong_quan(X, y),
        "do_lech": do_lech,
        "cau_truc": bang_cau_truc(X, y, mo_ta, do_lech),
    }


# ---------- Hình ----------
def so_vn(v, le=0):
    """Số kiểu Việt Nam: 31.714 và 53,4."""
    return f"{v:,.{le}f}".translate(str.maketrans(",.", ".,"))


def truc_vn(truc, le=0):
    truc.set_major_formatter(lambda v, _: so_vn(v, le))


def ve_hist_shares(b):
    hinh, ax = plt.subplots(figsize=(7, 3.8), layout="constrained")
    for lop, chon in ((0, b["den"] <= NGUONG_PHO_BIEN), (1, b["tu"] >= NGUONG_PHO_BIEN)):
        c = b[chon]
        ax.bar(c["tu"], c["so_bai"], c["den"] - c["tu"], align="edge", color=MAU[lop],
               edgecolor="white", linewidth=0.5, hatch="///" if lop == 0 else None,
               label=f"{TEN_LOP[lop]}: {so_vn(c['so_bai'].sum())} bài")
    ax.axvline(NGUONG_PHO_BIEN, color=CHU, linestyle="--", linewidth=1.3, label="Ngưỡng 1.400")
    ax.set(xscale="log", xlabel="Số lượt chia sẻ (thang log)", ylabel="Số bài")
    truc_vn(ax.xaxis), truc_vn(ax.yaxis)
    ax.grid(axis="y")
    ax.legend(frameon=False)
    return hinh


def ve_boxplot(b):
    hinh, truc = plt.subplots(3, 4, figsize=(9.5, 7), layout="constrained")
    for ax, (bien, nhom) in zip(truc.flat, b.groupby("bien", sort=False)):
        moc = [{"med": d.trung_vi, "q1": d.q1, "q3": d.q3, "whislo": d.rau_duoi,
                "whishi": d.rau_tren, "label": d.lop} for d in nhom.itertuples()]
        ve = ax.bxp(moc, showfliers=False, patch_artist=True, widths=0.5,
                    medianprops={"color": CHU, "linewidth": 1.8})
        for hop, lop in zip(ve["boxes"], (0, 1)):
            hop.set(facecolor=MAU[lop], hatch="///" if lop == 0 else None)
        ax.set_title(bien, fontsize=9)
        if nhom["thang"].iloc[0] == "log1p":
            tran = np.expm1(nhom["rau_tren"].max())
            day = np.expm1(nhom["rau_duoi"].min())
            moc_truc = [0, 1, 3, 10, 30, 100, 300, 1000, 3000, 10_000, 30_000]
            if day > tran / 20:  # khoảng hẹp cần mốc dày hơn
                moc_truc = [1000, 2000, 3000, 5000, 7000, 10_000, 15_000]
            hien = [v for v in moc_truc if day * 0.7 <= v <= tran * 1.1]
            ax.set_yticks(np.log1p(hien), [so_vn(v) for v in hien])
        else:
            ax.yaxis.set_major_formatter(lambda v, _: f"{v:g}".replace(".", ","))
        ax.grid(axis="y")
    return hinh


def ve_popular(bang, chung, nhan_x, xoay=0, doc=None):
    """Điểm và khoảng tin cậy 95% của tỷ lệ Popular từng nhóm, so với tỷ lệ chung của train."""
    hinh, ax = plt.subplots(figsize=(8, 4), layout="constrained")
    x, t = np.arange(len(bang)), bang["ty_le_popular"] * 100
    ax.errorbar(x, t, [t - bang["ktc95_duoi"] * 100, bang["ktc95_tren"] * 100 - t], fmt="o",
                color=MAU[1], ecolor=CHU, elinewidth=1, capsize=3, markersize=7,
                label="Tỷ lệ Popular, khoảng tin cậy 95%")
    ax.axhline(chung * 100, color=CHU, linestyle="--", linewidth=1,
               label=f"Chung trên train: {so_vn(chung * 100, 1)}%")
    if doc is not None:
        ax.axvline(doc, color="#666666", linestyle=":", linewidth=1.5, label="Mốc chia bài cũ | bài mới")
    nhan = [f"{ten}\n(n={so_vn(n)})" if not xoay else ten for ten, n in zip(bang["nhom"], bang["so_bai"])]
    ax.set_xticks(x, nhan, rotation=xoay)
    ax.set(xlabel=nhan_x, ylabel="Tỷ lệ Popular (%)")
    ax.grid(axis="y")
    ax.margins(y=0.12)
    hinh.legend(loc="outside upper center", ncols=3, frameon=False)
    return hinh


def ve_tuong_quan(truoc, sau):
    """|r| của 58 biến; một dải màu theo độ sáng nên in đen trắng vẫn đọc được. Dấu ở bảng CSV."""
    hinh, truc = plt.subplots(1, 2, figsize=(11, 5.8), layout="constrained", sharey=True)
    # Xếp các biến cùng nhóm cạnh nhau; trong CSV gốc hai biến của nhóm đầu nằm tách ra
    ten_nhom = [TU_DIEN[c][0] for c in truoc["bien"]]
    thu_tu = sorted(range(len(ten_nhom)), key=lambda i: ten_nhom.index(ten_nhom[i]))
    nhom = pd.Series([ten_nhom[i] for i in thu_tu])
    khoi = nhom.groupby((nhom != nhom.shift()).cumsum()).agg(
        ten="first", dau=lambda s: s.index[0], cuoi=lambda s: s.index[-1])
    for ax, b, ten in ((truc[0], truoc, "Dữ liệu gốc"), (truc[1], sau, "Sau khi chặn phân vị 1%–99%")):
        anh = ax.imshow(b.drop(columns="bien").abs().to_numpy()[np.ix_(thu_tu, thu_tu)], cmap="Blues", vmin=0, vmax=1)
        ax.set_title(ten, fontsize=10)
        for d in khoi["dau"][1:]:
            ax.axhline(d - 0.5, color="#666666", linewidth=0.5)
            ax.axvline(d - 0.5, color="#666666", linewidth=0.5)
        giua = (khoi["dau"] + khoi["cuoi"]) / 2
        ax.set_yticks(giua, khoi["ten"], fontsize=8)
        ax.set_xticks(giua, khoi["ten"], rotation=60, ha="right", rotation_mode="anchor", fontsize=8)
        ax.tick_params(length=0)
    thanh = hinh.colorbar(anh, ax=truc, shrink=0.6, label="|r| Pearson")
    thanh.ax.yaxis.set_major_formatter(lambda v, _: f"{v:.1f}".replace(".", ","))
    return hinh


def ve_do_lech(b):
    b = b.sort_values("chung", ignore_index=True)
    hinh, ax = plt.subplots(figsize=(7.5, 11), layout="constrained")
    ax.axvspan(-1, 1, color="#eeeeee", label="|độ lệch| ≤ 1")
    vi_tri = np.arange(len(b))
    ax.hlines(vi_tri, b["unpopular"], b["popular"], color="#999999", linewidth=1)
    ax.plot(b["unpopular"], vi_tri, "s", color=MAU[0], markersize=5, label=TEN_LOP[0])
    ax.plot(b["popular"], vi_tri, "o", color=MAU[1], markersize=5, markerfacecolor="white",
            markeredgewidth=1.5, label=TEN_LOP[1])
    ax.set_xscale("symlog", linthresh=1)
    moc = [-10, -5, -2, -1, 0, 1, 2, 5, 10, 20, 50]
    ax.set_xticks(moc, [str(m) for m in moc])
    ax.set_yticks(vi_tri, b["bien"], fontsize=7.5)
    ax.set_ylim(-1, len(b))
    ax.set_xlabel("Độ lệch trong từng lớp (tuyến tính trong [−1, 1], log ở ngoài)")
    ax.grid(axis="x")
    ax.legend(loc="lower right")
    return hinh


def ve_tat_ca(b, y):
    """{tên file: hình} từ các bảng đã tính."""
    # Tháng nằm ngang mốc chia: ngày của timedelta 132, tính theo vị trí trên trục tháng
    moc = NGAY_THU_THAP - pd.Timedelta(days=MOC_THOI_GIAN)
    vi_tri = list(b["popular_theo_thang"]["nhom"]).index(f"{moc:%Y-%m}")
    doc = vi_tri - 0.5 + (moc.day - 1) / moc.days_in_month
    return {
        "hist_shares": ve_hist_shares(b["hist_shares"]),
        "boxplot": ve_boxplot(b["boxplot"]),
        "popular_theo_chu_de": ve_popular(b["popular_theo_chu_de"], y.mean(), "Chủ đề"),
        "popular_theo_ngay": ve_popular(b["popular_theo_ngay"], y.mean(), "Ngày đăng"),
        "popular_theo_thang": ve_popular(b["popular_theo_thang"], y.mean(),
                                         "Tháng đăng (tính từ timedelta)", 60, doc),
        "tuong_quan": ve_tuong_quan(b["tuong_quan"], b["tuong_quan_sau_chan"]),
        "do_lech": ve_do_lech(b["do_lech"]),
    }


def main():
    THU_MUC_KET_QUA.mkdir(parents=True, exist_ok=True)
    X, y = doc_phan("train")
    bang = bang_ket_qua(X, y, doc_mo_ta_train())
    for ten, b in bang.items():
        ghi_csv(b, THU_MUC_KET_QUA / f"{ten}.csv")
        if not ten.startswith("tuong_quan"):
            print(f"--- {ten}\n{b.to_string(index=False)}")
    for ten, hinh in ve_tat_ca(bang, y).items():
        hinh.savefig(THU_MUC_KET_QUA / f"{ten}.png", dpi=170, facecolor="white")
        plt.close(hinh)


if __name__ == "__main__":
    main()
