"""Hình của báo cáo nghiên cứu cải tiến (report/27), vẽ từ các CSV trong results/nghien_cuu/.

Chạy: docker compose run --rm lab python src/plot_research.py
"""

import pandas as pd

from data import GOC_REPO
from eda import CHU, MAU, plt, so_vn

TM = GOC_REPO / "results" / "nghien_cuu"
BUOC = {"C0": "C0: mô hình cuối", "C1": "+ trọng số riêng", "K20": "+ 20 khoảng", "K20_S8": "+ phụ thuộc một cha", "K20_S8_HB": "+ thứ hạng gần đây",
        "TB_3": "TB3: trung bình 3 mô hình", "M13": "Random Forest", "GBM_HB": "Gradient Boosting"}


def ve():
    """Trái: từng bước cải tiến trên 5 fold. Phải: Log Loss từng kỳ 30 ngày khi học lại đều."""
    hinh, (a, b) = plt.subplots(1, 2, figsize=(9.5, 3.7), layout="constrained", width_ratios=(1, 1.2))
    pt = pd.read_csv(TM / "phat_trien.csv").set_index("cau_hinh")["5_fold_log_loss"]
    for i, (ma, ten) in enumerate(BUOC.items()):
        mau = MAU[0] if ma == "C0" else "#808080" if ma in ("M13", "GBM_HB") else MAU[1]
        a.plot(pt[ma], i, "D" if ma in ("C0", "TB_3") else "o", color=mau, markersize=7)
        a.annotate(so_vn(pt[ma], 3), (pt[ma], i), (8, 0), textcoords="offset points", va="center")
    a.axhline(5.5, color="#c0c0c0", linewidth=0.8)
    a.set_yticks(range(len(BUOC)), BUOC.values())
    a.set_ylim(len(BUOC) - 0.5, -0.5)
    a.set_xlim(0.596, 0.635)
    a.set_xticks([0.60, 0.61, 0.62, 0.63])
    a.set(xlabel="Log Loss (thấp là tốt)", title="5 fold, phần phát triển")
    a.grid(axis="x")
    k = pd.read_csv(TM / "hang_thang_tung_ky.csv").query("tre == 0 and ky < 22").pivot(index="ky", columns="cau_hinh", values="log_loss")
    for ma, mau, dau, ten in (("C0", MAU[0], "o", "C0: mô hình cuối"), ("TB_3", MAU[1], "s", "TB3")):
        b.plot(k.index, k[ma], "-", marker=dau, color=mau, markersize=4.5, label=ten)
    b.set(xlabel="Kỳ 30 ngày, từ cũ đến mới", ylabel="Log Loss", title="Học lại mỗi 30 ngày")
    b.set_xticks(range(1, 22, 4))
    b.legend(frameon=False, labelcolor=CHU)
    b.grid(axis="y")
    for truc in (a.xaxis, b.yaxis):
        truc.set_major_formatter(lambda v, _: so_vn(v, 2))
    return hinh


if __name__ == "__main__":
    ve().savefig(TM / "nghien_cuu.png", dpi=200)
