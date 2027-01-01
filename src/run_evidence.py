"""Naive Bayes chọn biến nói gì về bài phổ biến: bằng chứng theo từng biến và độ ổn định theo thời gian (report/32).

Khám phá, chỉ dùng phần phát triển. Chạy: docker compose run --rm lab python src/run_evidence.py
Sinh: results/nghien_cuu_du_lieu/{bang_chung,bang_chung_khoang}.csv, bang_chung.png
"""

import run_research_data as rd  # đặt số luồng trước khi nạp NumPy
import run_research as rr

import numpy as np
import pandas as pd

from data import ghi_csv
from split import doc_mo_ta_train, doc_url_train

MA, B = "SEL20_LICH_BO", 5


def ty_so(M, y, k):
    """log P(ô | 1) / P(ô | 0), Laplace 1."""
    d = np.array([np.bincount(M[y == c], minlength=k) + 1.0 for c in (0, 1)])
    p = np.log(d / d.sum(axis=1, keepdims=True))
    return p[1] - p[0]


def nhom(x):
    """(mã nhóm, nhãn nhóm): biến ít giá trị giữ nguyên, còn lại chia 5 nhóm bằng nhau."""
    gt = np.unique(x)
    if len(gt) <= 12:
        return np.searchsorted(gt, x), [f"{g:g}" for g in gt]
    cat = np.unique(np.quantile(x, np.linspace(0, 1, B + 1)[1:-1]))
    m = np.unique(np.searchsorted(cat, x, "right"), return_inverse=True)[1]  # bỏ nhóm rỗng
    ten = [f"[{x[m == i].min():.4g}; {x[m == i].max():.4g}]" for i in range(m.max() + 1)]
    return m, ten


TEN = {"kw_avg_avg": "Độ phổ biến TB của từ khóa (kw_avg_avg)", "self_reference_avg_sharess": "Lượt chia sẻ TB của bài Mashable được dẫn", "self_reference_min_shares": "Lượt chia sẻ thấp nhất của bài được dẫn",
       "kw_min_avg": "Từ khóa yếu nhất (kw_min_avg)", "is_weekend": "Đăng cuối tuần", "LDA_00": "Chủ đề LDA 0", "LDA_04": "Chủ đề LDA 4", "thang_hang": "Tháng đăng", "num_hrefs": "Số liên kết",
       "global_subjectivity": "Mức chủ quan của bài", "data_channel_is_entertainment": "Kênh Entertainment", "data_channel_is_tech": "Kênh Tech", "data_channel_is_socmed": "Kênh Social Media", "weekday_is_saturday": "Đăng thứ Bảy"}


def ve(tom, chung):
    from eda import CHU, MAU, plt
    b = tom[tom["bien"].isin(TEN)].iloc[::-1].reset_index(drop=True)
    hinh, a = plt.subplots(figsize=(8.6, 5.2), layout="constrained")
    lo, hi = 100 * b["ty_le_popular_thap_nhat"], 100 * b["ty_le_popular_cao_nhat"]
    a.hlines(b.index, lo, hi, color="#c8c8c8", linewidth=2, zorder=1)
    a.scatter(lo, b.index, s=46, color=MAU[0], marker="o", zorder=2, label="Nhóm ít phổ biến nhất")
    a.scatter(hi, b.index, s=46, color=MAU[1], marker="s", zorder=2, label="Nhóm phổ biến nhất")
    a.axvline(100 * chung, color="#808080", linestyle="--", linewidth=0.9, label="Mọi bài")
    a.set_yticks(b.index, [TEN[c] for c in b["bien"]])
    a.set(xlabel="Tỷ lệ bài từ 1.400 lượt chia sẻ trở lên (%)")
    a.grid(axis="x")
    a.legend(frameon=False, labelcolor=CHU, loc="upper center", bbox_to_anchor=(0.4, 1.09), ncols=3)
    hinh.savefig(rd.THU_MUC / "bang_chung.png", dpi=200)


def main():
    rd.DL.update(shares=doc_mo_ta_train()["shares"], url=doc_url_train())
    X, y, ngay = rr.doc_phat_trien()
    Z, v = rd.bo_bien(X, ngay, rd.CAU_HINH[MA][2]), y.to_numpy()
    m = rd.CAU_HINH[MA][1]().fit(Z, y, ngay)
    F = m.khoi_.transform(Z)[:, m.chon_] / m.T_  # đóng góp của từng biến vào log-odds sau hiệu chỉnh
    ky = pd.qcut(-ngay, 4, labels=False).to_numpy()  # 0 là giai đoạn cũ nhất
    tom, chi = [], []
    for j, c in enumerate(Z.columns[m.chon_]):
        x = Z[c].to_numpy(dtype=np.float64)
        k, ten = nhom(x)
        g = ty_so(k, v, len(ten))
        q = np.array([ty_so(k[ky == t], v[ky == t], len(ten)) for t in range(4)])
        du = np.array([[((k == i) & (ky == t)).sum() for i in range(len(ten))] for t in range(4)])
        ro = np.abs(g) >= 0.1  # nhóm có tỷ số khả dĩ lệch ít nhất khoảng 10%
        xet = ro & (du >= 30)
        on = (np.sign(q) == np.sign(g))[xet].mean() if xet.any() else np.nan
        tom.append({"thu_tu_chon": j + 1, "bien": c, "dong_gop_tb": np.abs(F[:, j] - F[:, j].mean()).mean(), "nhom_cao_nhat": ten[int(g.argmax())], "ty_le_popular_cao_nhat": v[k == g.argmax()].mean(),
                    "nhom_thap_nhat": ten[int(g.argmin())], "ty_le_popular_thap_nhat": v[k == g.argmin()].mean(), "ty_le_cung_chieu_4_giai_doan": on})
        for i, t in enumerate(ten):
            chi.append({"bien": c, "nhom": i, "khoang": t, "so_bai": int((k == i).sum()), "ty_le_popular": v[k == i].mean(), "log_ty_so": g[i]} | {f"log_ty_so_gd{t2 + 1}": q[t2, i] if du[t2, i] >= 30 else np.nan for t2 in range(4)})  # ít hơn 30 bài thì để trống
    tom = pd.DataFrame(tom).sort_values("dong_gop_tb", ascending=False).round(6)
    ghi_csv(tom, rd.THU_MUC / "bang_chung.csv")
    ghi_csv(pd.DataFrame(chi).round(6), rd.THU_MUC / "bang_chung_khoang.csv")
    ve(tom, v.mean())
    print(f"Popular chung {v.mean():.3f}\n", tom.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
