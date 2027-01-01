"""Chỉ số đánh giá, kiểm định chéo 5 fold dùng chung và hai baseline M0, M0b (đề cương 4.1, 5.3).

Mọi mô hình có chung giao diện: fit(X, y) và log_xac_suat(X) trả về mảng n x 2 gồm log P(0|x),
log P(1|x). Chỉ số tính từ log hậu nghiệm này, không từ xác suất đã làm tròn hay đã chặn.

Quy ước:
* Nhãn: Popular khi log-odds >= 0, tức P(1|x) >= 0,5; bằng nhau thì chọn Popular.
* Precision, Recall, F1 bằng 0 khi mẫu số bằng 0.
* ECE: 10 khoảng đều [j/10, (j+1)/10), khoảng cuối chứa cả 1; khoảng rỗng bỏ qua.
* Fold đánh số 1-5; fold k ứng với giá trị k-1 trong configs/fold.csv.

Chạy: docker compose run --rm lab python src/evaluation.py
Sinh: results/m0/ (chỉ dùng train)
"""

import argparse
import time
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.stats import rankdata

from data import COT_NGOAI_X, GOC_REPO, ghi_csv
from split import SO_FOLD, doc_fold, doc_phan, kiem_tra_quyen, them_tham_so_phan

THU_MUC_KET_QUA = GOC_REPO / "results" / "m0"
EPS_CHAN = np.finfo(np.float64).eps  # 2,2e-16, cùng mức chặn với log_loss của scikit-learn
CHI_SO_NHAN = ["accuracy", "precision", "recall", "macro_f1"]
CHI_SO_XAC_SUAT = ["roc_auc", "log_loss", "log_loss_chan", "brier", "ece"]
CHU_SO_LOG_ODDS, CHU_SO_P = 8, 6  # số chữ số có nghĩa trong file dự đoán


# ---------- Chỉ số trên nhãn ----------
def ma_tran_nham_lan(y, nhan):
    """(TP, FP, FN, TN), lớp dương là Popular = 1."""
    y, nhan = np.asarray(y) == 1, np.asarray(nhan) == 1
    return tuple(int(v.sum()) for v in (y & nhan, ~y & nhan, y & ~nhan, ~y & ~nhan))


def ti_so(tu, mau):
    """tu / mau; quy ước bằng 0 khi mẫu số bằng 0."""
    return tu / mau if mau else 0.0


def f1(tp, fp, fn):
    """F1 = 2TP / (2TP + FP + FN), bằng 2PR/(P+R) nhưng chỉ có một mẫu số để xét."""
    return ti_so(2 * tp, 2 * tp + fp + fn)


# ---------- Chỉ số trên xác suất ----------
def roc_auc(y, diem):
    """Xác suất một bài Popular có điểm cao hơn một bài Unpopular, hòa tính 1/2 (Mann-Whitney).

    Chỉ có một lớp thì không xác định, trả về NaN.
    """
    duong = np.asarray(y) == 1
    n1, n0 = int(duong.sum()), int((~duong).sum())
    if n1 == 0 or n0 == 0:
        return np.nan
    return (rankdata(diem)[duong].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def log_tu_xac_suat(p):
    """log của (1-p, p) sau khi chặn p vào [EPS_CHAN, 1-EPS_CHAN]. Nơi DUY NHẤT có quy tắc chặn.

    Dùng cho mô hình chỉ cho xác suất, không cho điểm log (Random Forest), và cho log_loss_chan.
    """
    p = np.clip(np.asarray(p, dtype=np.float64), EPS_CHAN, 1 - EPS_CHAN)
    return np.column_stack([np.log(1 - p), np.log(p)])


def log_loss(y, log_p):
    """-trung bình log P(lớp đúng)."""
    return -np.mean(log_p[np.arange(len(y)), np.asarray(y)])


def ece(y, p, so_khoang=10):
    """Trung bình |xác suất trung bình - tỷ lệ Popular| của các khoảng, trọng số là tỷ lệ mẫu."""
    y, p = np.asarray(y), np.asarray(p)
    k = np.minimum((p * so_khoang).astype(int), so_khoang - 1)
    lech = np.bincount(k, weights=p - y, minlength=so_khoang)  # n_j * (tb p - tb y) của khoảng j
    return np.abs(lech).sum() / len(y)


def chi_so(y, log_p, chi_nhan=False):
    """Mọi chỉ số của một tập dự đoán. chi_nhan: mô hình không cho xác suất, chỉ chấm nhãn (M0)."""
    y, log_p = np.asarray(y), np.asarray(log_p, dtype=np.float64)
    if len(y) == 0 or log_p.shape != (len(y), 2) or not np.isin(y, (0, 1)).all():
        raise ValueError("Cần y gồm 0/1, khác rỗng, và log_p có đúng 2 cột")
    if np.isnan(log_p).any() or (log_p > 1e-9).any():
        raise ValueError("log_p có NaN hoặc giá trị dương")
    z = log_p[:, 1] - log_p[:, 0]
    tp, fp, fn, tn = ma_tran_nham_lan(y, z >= 0)
    ra = {"accuracy": (tp + tn) / len(y), "precision": ti_so(tp, tp + fp),
          "recall": ti_so(tp, tp + fn), "macro_f1": (f1(tp, fp, fn) + f1(tn, fn, fp)) / 2}
    if chi_nhan:
        ra |= dict.fromkeys(CHI_SO_XAC_SUAT, np.nan)
    else:
        p = np.exp(log_p[:, 1])
        ra |= {"roc_auc": roc_auc(y, z), "log_loss": log_loss(y, log_p),
               "log_loss_chan": log_loss(y, log_tu_xac_suat(p)),
               "brier": np.mean((p - y) ** 2), "ece": ece(y, p)}
    return ra | {"tp": tp, "fp": fp, "fn": fn, "tn": tn}


# ---------- Baseline ----------
class XacSuatCoDinh:
    """M0b: mọi bài nhận cùng xác suất, bằng tỷ lệ lớp của phần học."""

    def fit(self, X, y):
        self.log_tien_nghiem_ = log_tien_nghiem(y)
        return self

    def log_xac_suat(self, X):
        return np.tile(self.log_tien_nghiem_, (len(X), 1))


class LopDaSo(XacSuatCoDinh):
    """M0: luôn đoán lớp đông nhất của phần học (hòa thì Popular). Chỉ chấm nhãn."""

    chi_nhan = True

    def log_xac_suat(self, X):
        popular = self.log_tien_nghiem_[1] >= self.log_tien_nghiem_[0]
        return np.tile([-np.inf, 0.0] if popular else [0.0, -np.inf], (len(X), 1))


def log_tien_nghiem(y):
    """log P(c) = log(N_c / N) của lớp 0 và 1; phần học phải có đủ hai lớp."""
    dem = np.bincount(np.asarray(y), minlength=2)
    if len(dem) != 2 or (dem == 0).any():
        raise ValueError(f"Phần học phải có đúng hai lớp 0 và 1, số mẫu mỗi lớp: {dem.tolist()}")
    return np.log(dem / dem.sum())


# ---------- Kiểm định chéo ----------
class QuyTrinh:
    """Tiền xử lý rồi mô hình, coi như một mô hình: cả hai chỉ học từ phần được đưa vào fit."""

    def __init__(self, tien_xu_ly, mo_hinh):
        self.tien_xu_ly, self.mo_hinh = tien_xu_ly, mo_hinh

    def fit(self, X, y):
        self.mo_hinh.fit(self.tien_xu_ly.fit_transform(X), y)
        return self

    def log_xac_suat(self, X):
        return self.mo_hinh.log_xac_suat(self.tien_xu_ly.transform(X))


@dataclass
class KetQua:
    """Kết quả một cấu hình: chỉ số và thời gian từng fold, dự đoán ngoài fold, 5 mô hình đã fit."""

    chi_so: pd.DataFrame
    thoi_gian: pd.DataFrame
    du_doan: pd.DataFrame
    mo_hinh: list


def chay_cv(X, y, cac_fold, tao):
    """Fit mô hình mới tao() trên phần học của từng fold, chấm trên phần kiểm định.

    Mỗi bài train được dự đoán đúng một lần, bởi mô hình không thấy bài đó khi học.
    """
    cam = [c for c in X if c in COT_NGOAI_X]
    if cam or not X.index.equals(y.index):
        raise ValueError(f"X có cột cấm {cam} hoặc X, y khác thứ tự dòng")
    bang, gio, mo_hinh = [], [], []
    log_p, so_fold = np.full((len(X), 2), np.nan), np.zeros(len(X), dtype=int)
    for k, (hoc, kd) in enumerate(cac_fold, 1):
        m, t0 = tao(), time.perf_counter()
        m.fit(X.iloc[hoc], y.iloc[hoc])
        t1 = time.perf_counter()
        log_p[kd] = m.log_xac_suat(X.iloc[kd])
        t2 = time.perf_counter()
        so_fold[kd] = k
        bang.append({"fold": k} | chi_so(y.iloc[kd], log_p[kd], getattr(m, "chi_nhan", False)))
        gio.append({"fold": k, "giay_fit": round(t1 - t0, 4), "giay_du_doan": round(t2 - t1, 4)})
        mo_hinh.append(m)
    if (so_fold == 0).any():
        raise ValueError("Có bài không nằm trong fold kiểm định nào")
    du_doan = pd.DataFrame({"dong_csv": X.index, "fold": so_fold, "y": y.to_numpy(),
                            "p_popular": np.exp(log_p[:, 1]), "log_odds": log_p[:, 1] - log_p[:, 0]})
    return KetQua(pd.DataFrame(bang), pd.DataFrame(gio), du_doan, mo_hinh)


# ---------- Bảng ----------
def gop(ket_qua, truong="chi_so"):
    """Ghép bảng từng fold của {mã cấu hình: KetQua} thành một bảng có cột cau_hinh."""
    return pd.concat([getattr(k, truong).assign(cau_hinh=ma) for ma, k in ket_qua.items()],
                     ignore_index=True).set_index("cau_hinh").reset_index()


def tong_hop(bang):
    """Trung bình 5 fold, độ lệch chuẩn giữa fold (chia cho 4) và sai số chuẩn = độ lệch chuẩn / căn 5.

    Độ lệch chuẩn đo mức dao động giữa các fold. Sai số chuẩn đo độ bất định của trung bình, và chỉ
    là xấp xỉ (thường quá nhỏ), vì phần học của các fold chồng lên nhau.
    """
    dai = bang.melt(["cau_hinh", "fold"], CHI_SO_NHAN + CHI_SO_XAC_SUAT, "chi_so", "v")
    b = dai.groupby(["cau_hinh", "chi_so"], sort=False)["v"].agg(
        trung_binh="mean", do_lech_chuan="std", nho_nhat="min", lon_nhat="max")
    b.insert(2, "sai_so_chuan", b["do_lech_chuan"] / np.sqrt(SO_FOLD))
    return b.reset_index()


def hieu_theo_fold(bang, cap, cot=("log_loss", "log_loss_chan", "macro_f1", "roc_auc", "brier", "ece")):
    """Với mỗi cặp (a, b): hiệu b - a trên cùng fold. Chỉ mô tả, không phải kiểm định thống kê."""
    theo = bang.set_index(["cau_hinh", "fold"])
    dong = []
    for a, b in cap:
        for c in cot:
            d = theo.loc[b, c] - theo.loc[a, c]
            dong.append({"a": a, "b": b, "chi_so": c, "hieu_b_tru_a": d.mean(),
                         "do_lech_chuan_hieu": d.std(), "so_fold_b_lon_hon": int((d > 0).sum())})
    return pd.DataFrame(dong)


def bang_tu_tin(ket_qua, nguong=0.99):
    """Mức tự tin của dự đoán ngoài fold, gộp 5 fold.

    ty_le_rat_tu_tin: phần bài có xác suất của lớp được đoán trên nguong; do_dung_khi_do: tỷ lệ
    đoán đúng trong số đó. Mô hình có xác suất đáng tin thì do_dung_khi_do cũng phải trên nguong.
    """
    dong = []
    for ma, k in ket_qua.items():
        z, y = k.du_doan["log_odds"], k.du_doan["y"]
        tu_tin = z.abs() > np.log(nguong / (1 - nguong))
        dung = (z >= 0) == (y == 1)
        dong.append({"cau_hinh": ma, "trung_vi_abs_log_odds": z.abs().median(),
                     "lon_nhat_abs_log_odds": z.abs().max(), "ty_le_rat_tu_tin": tu_tin.mean(),
                     "do_dung_khi_do": dung[tu_tin].mean(),
                     "so_bai_p_bang_0_hoac_1": int(k.du_doan["p_popular"].isin([0, 1]).sum())})
    return pd.DataFrame(dong)


def chon_cau_hinh(bang):
    """Quy tắc chọn của đề cương 5.1, áp dụng trên bảng chỉ số từng fold.

    1. Lấy cấu hình có trung bình Macro-F1 cao nhất; s là độ lệch chuẩn giữa fold của chính nó.
    2. Ứng viên: mọi cấu hình có trung bình Macro-F1 thấp hơn mức cao nhất KHÔNG QUÁ s.
    3. Chọn ứng viên có trung bình Log Loss thấp nhất.
    Trả về (mã được chọn, bảng xếp hạng).
    """
    g = bang.groupby("cau_hinh", sort=False)
    b = g[["macro_f1", "log_loss"]].mean()
    dau = b["macro_f1"].idxmax()
    s = g["macro_f1"].std()[dau]
    b["kem_cao_nhat"] = b.loc[dau, "macro_f1"] - b["macro_f1"]
    b["nguong_s"] = s
    b["ung_vien"] = ((b["kem_cao_nhat"] <= s) | (b.index == dau)).astype(int)
    chon = b.loc[b["ung_vien"] == 1, "log_loss"].idxmin()
    b["duoc_chon"] = (b.index == chon).astype(int)
    return chon, b.reset_index()


# ---------- Lưu ----------
def lam_tron_nghia(v, chu_so):
    """Làm tròn theo số chữ số có nghĩa."""
    return [float(f"{x:.{chu_so}g}") for x in v]


def luu_ket_qua(thu_muc, ket_qua, them=None, luu_du_doan=True):
    """Ghi chi_so_fold, tong_hop, thoi_gian và du_doan_<mã>.csv; them là {tên file: bảng}.

    Chỉ số ghi 6 chữ số thập phân, tính từ giá trị CHƯA làm tròn. File dự đoán làm tròn log_odds
    còn 8 và p_popular còn 6 chữ số có nghĩa để mỗi file dưới 1,5 MB. thoi_gian.csv thay đổi mỗi
    lần chạy; các file khác chạy lại cho kết quả như cũ. luu_du_doan: True, False, hoặc danh sách mã
    cần lưu dự đoán khi có nhiều cấu hình.
    """
    thu_muc.mkdir(parents=True, exist_ok=True)
    bang = gop(ket_qua)
    ra = {"chi_so_fold.csv": bang, "tong_hop.csv": tong_hop(bang)} | (them or {})
    for ten, b in ra.items():
        ghi_csv(b.round(6), thu_muc / ten)
        print(f"--- {ten}\n{b.round(4).to_string(index=False)}")
    ghi_csv(gop(ket_qua, "thoi_gian"), thu_muc / "thoi_gian.csv")
    can = ket_qua if luu_du_doan is True else luu_du_doan or ()
    for ma in can:
        d = ket_qua[ma].du_doan
        if np.isinf(d["log_odds"]).any():  # M0 không có xác suất, chỉ lưu nhãn
            d = d[["dong_csv", "fold", "y"]].assign(nhan=(d["log_odds"] >= 0).astype(int))
        else:
            d = d.assign(p_popular=lam_tron_nghia(d["p_popular"], CHU_SO_P),
                         log_odds=lam_tron_nghia(d["log_odds"], CHU_SO_LOG_ODDS))
        ghi_csv(d, thu_muc / f"du_doan_{ma}.csv")


def doc_train_cv(mo_ta, argv=None):
    """Đọc --phan rồi trả về (X, y, 5 fold) của train.

    Các script kiểm định chéo chỉ có nghĩa trên train. Phần khác bị từ chối: chưa có tag thì
    PermissionError, có tag thì SystemExit, vì việc chấm test thuộc script riêng của ngày 21.
    """
    phan = them_tham_so_phan(argparse.ArgumentParser(description=mo_ta)).parse_args(argv).phan
    kiem_tra_quyen(phan)
    if phan != "train":
        raise SystemExit("Script này chỉ chạy kiểm định chéo trên train.")
    return *doc_phan("train"), doc_fold()


def main():
    X, y, cac_fold = doc_train_cv("Baseline M0, M0b")
    luu_ket_qua(THU_MUC_KET_QUA, {ma: chay_cv(X, y, cac_fold, lop)
                                  for ma, lop in (("M0", LopDaSo), ("M0b", XacSuatCoDinh))})


if __name__ == "__main__":
    main()
