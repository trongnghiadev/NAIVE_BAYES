"""Chọn mức phạt lam của Naive Bayes có trọng số theo thứ tự thời gian. Thí nghiệm khám phá, chỉ dùng TRAIN.

Tiếp nối run_improvements.py: ở đó lam chọn bằng fold ngẫu nhiên (C1) và mô hình hỏng khi học từ ít bài cũ. C4 giống
hệt C1, chỉ khác là lam chọn bằng cách học bài cũ, chấm bài mới hơn BÊN TRONG phần học.

Kế hoạch và tiêu chí ghi trước khi chạy: report/26_muc_phat_theo_thoi_gian.md.

Chạy: docker compose run --rm lab python src/run_time_penalty.py
Sinh: results/muc_phat_thoi_gian/
"""

import run_improvements as ri  # đặt số luồng trước khi nạp NumPy

from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context

import pandas as pd

from data import GOC_REPO, ghi_csv
from evaluation import doc_train_cv, gop, hieu_theo_fold
from split import doc_mo_ta_train
from weighted_nb import NBCaiTien

THU_MUC_KET_QUA = GOC_REPO / "results" / "muc_phat_thoi_gian"
CAC_CAP = (("chính", [("C0", "C4")]), ("phụ", [("C1", "C4"), ("C0", "C1")]))
CACH_CHAM = ("5_fold", 6, 10)  # 6 khối như lần trước; 10 khối để xem kết luận có phụ thuộc cách cắt không


def main():
    X, y, cac_fold = doc_train_cv("Chọn mức phạt theo thời gian")
    mo_ta = doc_mo_ta_train()
    ri.DL.update(du_lieu=(X, y, cac_fold, mo_ta), cau_hinh={
        "C0": NBCaiTien, "C1": lambda: NBCaiTien(True), "C4": lambda: NBCaiTien(True, ngay=mo_ta["timedelta"])})
    viec = [(ma, cach) for cach in CACH_CHAM for ma in ("C4", "C1", "C0")]
    with ProcessPoolExecutor(4, mp_context=get_context("fork")) as ho:
        ra = dict(zip(viec, ho.map(ri.mot_viec, viec)))
    kq = {ma: ra[ma, "5_fold"] for ma in ("C0", "C1", "C4")}
    bang = gop(kq)
    cap = [c for _, ds in CAC_CAP for c in ds]
    chon = [{"cach_cham": "5_fold", "cau_hinh": ma, "lan": k, "lam": m.lam_, "so_w_am": int((m.w_ < 0).sum())}
            for ma in ("C1", "C4") for k, m in enumerate(kq[ma].mo_hinh, 1)]
    ket = {"chi_so_fold.csv": bang, "hieu_theo_fold.csv": hieu_theo_fold(bang, cap),
           "cap_5_fold.csv": ri.bang_cap({ma: (y.to_numpy(), k.du_doan["log_odds"].to_numpy()) for ma, k in kq.items()}, None, CAC_CAP)}
    for so_khoi in CACH_CHAM[1:]:
        tg = {ma: ra[ma, so_khoi] for ma in ("C0", "C1", "C4")}
        ket[f"cua_so_{so_khoi}_khoi.csv"] = ri.bang_thoi_gian(tg)
        ket[f"cap_{so_khoi}_khoi.csv"] = ri.bang_cap({ma: (d["y"].to_numpy(), d["z"].to_numpy()) for ma, d in tg.items()},
                                                     tg["C0"]["timedelta"], CAC_CAP)
        chon += [{"cach_cham": f"{so_khoi}_khoi", "cau_hinh": ma, "lan": k, "lam": g["lam"].iloc[0]}
                 for ma in ("C1", "C4") for k, g in tg[ma].groupby("cua_so")]
    ket["lam_duoc_chon.csv"] = pd.DataFrame(chon).astype({"so_w_am": "Int64"})
    THU_MUC_KET_QUA.mkdir(parents=True, exist_ok=True)
    for ten, b in ket.items():
        b = b.round({c: 6 for c in b.select_dtypes("float") if c != "lam"})
        ghi_csv(b, THU_MUC_KET_QUA / ten)
        print(f"--- {ten}\n{b.round(6).to_string(index=False)}")


if __name__ == "__main__":
    main()
