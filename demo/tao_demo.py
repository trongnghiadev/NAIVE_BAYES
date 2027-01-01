"""Sinh demo/demo.html: một trang chạy không cần mạng, không cần cài đặt.

Trang cho chọn một trong 40 bài của tập kiểm thử (rút ngẫu nhiên, seed 42, không chọn theo kết quả), hiện
P(Popular) trước và sau Temperature Scaling, nhãn đoán, nhãn thật và các đặc trưng đẩy điểm log mạnh nhất.
Mô hình là M9 đã khóa, học lại trên toàn tập huấn luyện; tổng đóng góp cộng tiên nghiệm phải bằng log-odds
đã lưu lúc chấm, nếu lệch quá 1e-9 thì dừng. Không tính lại chỉ số nào.

Chạy: docker compose run --rm lab python demo/tao_demo.py
"""

import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

GOC = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(GOC / "src"))

from data import TU_DIEN, doc_goc  # noqa: E402
from locked_config import MoHinhKhoa  # noqa: E402
from split import doc_phan  # noqa: E402

SO_BAI, SEED, SO_DAC_TRUNG = 40, 42, 6


def tieu_de(url):
    """Tên bài suy ra từ phần cuối của địa chỉ, vì CSV không có tiêu đề."""
    return re.sub(r"[-_]+", " ", url.strip().rstrip("/").split("/")[-1]).strip().capitalize()


def main():
    cau_hinh = json.loads((GOC / "configs" / "khoa.json").read_text(encoding="utf-8"))["mo_hinh"]["M9"]
    X, y = doc_phan("train")
    Xt, yt = doc_phan("test", cho_phep_test=True)
    du_doan = pd.read_csv(GOC / "results" / "kiem_thu" / "test" / "du_doan.csv").set_index("dong_csv")
    vi_tri = np.sort(np.random.default_rng(SEED).choice(len(Xt), SO_BAI, replace=False))
    Xc, T = Xt.iloc[vi_tri], cau_hinh["hieu_chinh"]["T"]

    m = MoHinhKhoa(cau_hinh).fit(X, y)
    rr, nb = m.nen.roi_rac, m.nen.mo_hinh
    M = rr.transform(Xc)
    M = np.asarray(M)
    dong_gop = np.stack([bang[1, M[:, i]] - bang[0, M[:, i]] for i, bang in enumerate(nb.log_p_)], axis=1)
    p1 = np.mean(np.asarray(y))
    nen = float(np.log(p1 / (1 - p1)))
    z = nen + dong_gop.sum(1)
    da_luu = du_doan.loc[Xc.index]
    if np.abs(z / T - da_luu["z_M9"].to_numpy()).max() > 1e-9:
        raise SystemExit("Điểm tính lại không khớp dự đoán đã lưu")

    goc = doc_goc().loc[Xc.index]
    url = goc[[c for c in goc.columns if c.strip() == "url"][0]]
    bai = []
    for j, dong in enumerate(Xc.index):
        manh = np.argsort(-np.abs(dong_gop[j]))[:SO_DAC_TRUNG]
        r = da_luu.loc[dong]
        bai.append({
            "ten": tieu_de(url.loc[dong]), "chu_de": r["chu_de"], "ngay": r["ngay_dang"], "shares": int(r["shares"]),
            "that": int(r["y"]), "doan": int(r["nhan_M9"]), "z": float(z[j]), "con": float(z[j] - nen - dong_gop[j][manh].sum()),
            "dt": [[TU_DIEN[X.columns[i]][1], float(Xc.iloc[j, i]), float(dong_gop[j, i])] for i in manh],
        })
    du_lieu = {"T": T, "tau": cau_hinh["tau"], "nen": nen, "bai": bai}
    mau = (GOC / "demo" / "mau.html").read_text(encoding="utf-8")
    html = mau.replace("/*DU_LIEU*/null", json.dumps(du_lieu, ensure_ascii=False).replace("</", "<\\/"))
    (GOC / "demo" / "demo.html").write_text(html, encoding="utf-8", newline="\n")
    print(f"Đã ghi demo/demo.html, {SO_BAI} bài, đúng {sum(b['that'] == b['doan'] for b in bai)}/{SO_BAI}")


if __name__ == "__main__":
    main()
