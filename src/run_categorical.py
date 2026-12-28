"""Chạy Categorical NB: M5 (equal-width) và M6 (equal-frequency) x 3/5/7/10 khoảng, alpha = 1.

Mã M5_10 nghĩa là M5 với 10 khoảng. Quy tắc chọn nhánh tốt nhất: evaluation.chon_cau_hinh.
Chạy: docker compose run --rm lab python src/run_categorical.py
Sinh: results/categorical/ (chỉ dùng train)
"""

import numpy as np
import pandas as pd

from categorical_nb import QuyTrinhPhanLoai
from data import GOC_REPO
from discretization import KIEU, SO_KHOANG
from evaluation import (bang_tu_tin, chay_cv, chon_cau_hinh, doc_train_cv, gop, hieu_theo_fold,
                        luu_ket_qua)

THU_MUC_KET_QUA = GOC_REPO / "results" / "categorical"
CAU_HINH = {f"{ma}_{b}": (kieu, b) for ma, kieu in zip(("M5", "M6"), KIEU) for b in SO_KHOANG}
ALPHA_LON = 10 ** 3.5  # alpha dùng để đo ảnh hưởng của K_i, mục 4.4 bước 8
CAP = [(f"M5_{b}", f"M6_{b}") for b in SO_KHOANG] + [("M5_3", "M5_10"), ("M6_3", "M6_10")]


def bang_chi_tiet(ket_qua):
    """Tổng K_i của 58 biến và số ô (biến, lớp, mã) có tần suất 0, trên từng fold."""
    return pd.DataFrame([
        {"cau_hinh": ma, "fold": k, "tong_k": int(m.mo_hinh.k.sum()),
         "so_o_tan_suat_0": sum(int((d == 0).sum()) for d in m.mo_hinh.dem_)}
        for ma, kq in ket_qua.items() for k, m in enumerate(kq.mo_hinh, 1)])


def thi_nghiem_k(X, y, cac_fold):
    """K_i đúng so với khai dư 2 nhóm rỗng ở mỗi biến số, tại alpha = 1 và 10^3,5 (M6, 10 khoảng)."""
    kq = {f"alpha_{ten}_khai_du_{du}": chay_cv(
              X, y, cac_fold, lambda: QuyTrinhPhanLoai("equal_frequency", 10, alpha, du))
          for ten, alpha in (("1", 1.0), ("10^3.5", ALPHA_LON)) for du in (0, 2)}
    b = gop(kq)
    b["ty_le_doan_popular"] = (b["tp"] + b["fp"]) / b[["tp", "fp", "fn", "tn"]].sum(axis=1)
    return b


def main():
    X, y, cac_fold = doc_train_cv("Categorical NB: M5, M6")
    kq = {ma: chay_cv(X, y, cac_fold, lambda: QuyTrinhPhanLoai(*ch)) for ma, ch in CAU_HINH.items()}
    bang = gop(kq)
    chon, xep_hang = chon_cau_hinh(bang)
    luu_ket_qua(THU_MUC_KET_QUA, kq, {
        "chon_nhanh.csv": xep_hang, "hieu_theo_fold.csv": hieu_theo_fold(bang, CAP),
        "muc_tu_tin.csv": bang_tu_tin(kq), "chi_tiet_k.csv": bang_chi_tiet(kq),
        "anh_huong_k.csv": thi_nghiem_k(X, y, cac_fold)})
    print(f"Nhánh Categorical được chọn: {chon}")


if __name__ == "__main__":
    main()
