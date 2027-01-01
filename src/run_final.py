"""Chấm test ngẫu nhiên, T1, T2 theo cấu hình khóa; mỗi phần đúng một lần, đúng thứ tự (đề cương 3.4, 5.5).

Trình tự của một phần: kiểm tra khóa -> học và dự đoán -> GHI dự đoán từng bài -> mới tính chỉ số, kiểm định.
Trước khi file dự đoán được ghi, chương trình không in chỉ số nào. Mọi lần chạy, kể cả lần lỗi, để lại dòng
trong nhat_ky_chay.jsonl (chỉ ghi thêm). Nếu lỗi:
* trước khi có file dự đoán: chưa ai thấy kết quả, chạy lại được nhưng phải nêu lý do bằng --chay-lai;
* sau khi có file dự đoán: lần chạy sau chỉ tính lại chỉ số từ đúng file đó, không học lại mô hình.

T1: phần bài cũ chia thành các khối thời gian liên tiếp; học khối 1..k, chấm khối k+1. T2: học toàn bộ bài cũ,
chấm bài mới. Cả hai dùng nguyên tham số khóa. Phân tích phụ định trước: _hoc_lai_T là T học lại trong phần học;
_alpha_ty_le là alpha khóa nhân (số bài phần học / số bài đã dùng để chọn alpha).
Số T1 chính là chỉ số gộp dự đoán của mọi cửa sổ (chi_so.csv); trung bình giữa các cửa sổ là số phụ.

Chạy khô (chỉ dùng train, KHÔNG phải kết quả): docker compose run --rm lab python src/run_final.py --chay-kho
Chấm thật, sau khi có tag: docker compose run --rm lab python src/run_final.py --phan <tên phần>
Sinh: results/kiem_thu/<phần>/, hoặc results/chay_kho/<phần>_gia/ khi chạy khô (--thu-muc: nơi khác, giữ cả dự đoán)
"""

import argparse
import hashlib
import json
import os
import platform
import shutil
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from calibration import log_p_tu_log_odds
from data import GOC_REPO, ghi_csv
from eda import CHU_DE, NGAY, gop_one_hot
from evaluation import CHI_SO_NHAN, CHI_SO_XAC_SUAT, chi_so
from hypothesis_tests import (CHI_SO_BOOTSTRAP, bootstrap, hoan_vi_macro_f1, hoan_vi_trung_binh, holm, khoang_tin_cay,
                              thanh_phan)
from locked_config import (TAG_BO_SUNG, TEN_BO_SUNG, MoHinhKhoa, doc_cau_hinh_khoa, nhan_theo_tau, sha256_van_ban,
                           ten_manifest_hien_hanh)
from split import MOC_THOI_GIAN, TAG_KHOA, doc_fold, doc_mo_ta, doc_phan, them_tham_so_phan
from threshold import chi_so_nguong

THU_MUC_THAT = GOC_REPO / "results" / "kiem_thu"
THU_MUC_KHO = GOC_REPO / "results" / "chay_kho"
THU_TU = ("test", "t1", "t2")
COT_MO_TA = ["cua_so", "dong_csv", "y", "timedelta", "shares", "chu_de", "ngay_dang"]


# ---------- Nguồn dữ liệu ----------
def chia_khoi(timedelta, so_khoi):
    """Mã khối 0..so_khoi-1 của từng bài, từ cũ đến mới; mọi bài cùng timedelta ở cùng khối.

    Ranh giới thứ j đặt sau ngày có số bài tích lũy gần j * n / so_khoi nhất, nên các khối gần bằng nhau.
    """
    td = np.asarray(timedelta)
    ngay, dem = np.unique(-td, return_counts=True)  # -timedelta tăng dần = từ cũ đến mới
    if len(ngay) < so_khoi:
        raise ValueError("Ít ngày hơn số khối")
    tich_luy = np.cumsum(dem)
    cuoi = [int(np.argmin(np.abs(tich_luy - j * len(td) / so_khoi))) for j in range(1, so_khoi)]
    if len(set(cuoi)) != so_khoi - 1:
        raise ValueError("Có ngày quá đông, không chia được các khối khác rỗng")
    return np.searchsorted(cuoi, np.searchsorted(ngay, -td), side="left")


def cac_cua_so(X, y, mo_ta, so_khoi):
    """[(X học, y học, X chấm, y chấm, mô tả phần chấm)] của CV cửa sổ mở rộng."""
    k = chia_khoi(mo_ta["timedelta"], so_khoi)
    return [(X[k < j], y[k < j], X[k == j], y[k == j], mo_ta[k == j]) for j in range(1, so_khoi)]


class NguonThat:
    """Dữ liệu thật. quyen là kết quả của việc kiểm tra khóa; split.doc_phan còn tự kiểm tra tag lần nữa."""

    def __init__(self, quyen):
        self.quyen = quyen

    def _doc(self, phan):
        return *doc_phan(phan, cho_phep_test=self.quyen), doc_mo_ta(phan, cho_phep_test=self.quyen)

    def cua_so(self, phan, ch):
        if phan == "t1":
            return cac_cua_so(*self._doc("t1"), ch["t1"]["so_khoi"])
        X, y, _ = self._doc("train" if phan == "test" else "t1")
        return [(X, y, *self._doc(phan))]


class NguonKho:
    """Chạy khô: cả ba phần giả đều lấy từ các bài được đưa vào (bài train), không đụng tới phần nào bị khóa.

    test giả: fold cuối, học trên các fold còn lại. t1 giả, t2 giả: bài train có timedelta trên và không quá mốc 132.
    """

    def __init__(self, X, y, mo_ta, fold_cham):
        self.X, self.y, self.mo_ta, self.fold_cham = X, y, mo_ta, fold_cham

    def cua_so(self, phan, ch):
        hoc, kd = self.fold_cham
        if phan == "test":
            return [(self.X.iloc[hoc], self.y.iloc[hoc], self.X.iloc[kd], self.y.iloc[kd], self.mo_ta.iloc[kd])]
        cu = (self.mo_ta["timedelta"] > MOC_THOI_GIAN).to_numpy()
        if phan == "t1":
            return cac_cua_so(self.X[cu], self.y[cu], self.mo_ta[cu], ch["t1"]["so_khoi"])
        return [(self.X[cu], self.y[cu], self.X[~cu], self.y[~cu], self.mo_ta[~cu])]


# ---------- Nhật ký ----------
class NhatKy:
    """File .jsonl chỉ ghi thêm; mỗi dòng là một sự kiện, đẩy xuống đĩa ngay.

    Máy tắt giữa lúc ghi có thể để lại dòng CUỐI bị cụt. Dòng đó được giữ nguyên, ngay sau nó là sự kiện dong_cut
    ghi SHA-256 của nó, và từ đó mới được bỏ qua. Dòng hỏng nào khác đều làm chương trình dừng.
    """

    def __init__(self, duong_dan):
        self.duong_dan = duong_dan

    def ghi(self, phan, su_kien, **them):
        self.duong_dan.parent.mkdir(parents=True, exist_ok=True)
        dong = {"luc": datetime.now(timezone.utc).isoformat(timespec="seconds"), "phan": phan, "su_kien": su_kien} | them
        with open(self.duong_dan, "a", encoding="utf-8", newline="\n") as f:
            f.write(json.dumps(dong, ensure_ascii=False) + "\n")
            f.flush()
            os.fsync(f.fileno())

    def _cac_dong(self):
        """[(nội dung thô, sự kiện hoặc None nếu không đọc được)]"""
        tho = self.duong_dan.read_bytes().split(b"\n") if self.duong_dan.is_file() else []
        ra = []
        for d in tho[:-1] if tho and not tho[-1] else tho:
            try:
                s = json.loads(d.decode("utf-8"))
                ra.append((d, s if isinstance(s, dict) and {"phan", "su_kien"} <= s.keys() else None))
            except ValueError:  # gồm cả lỗi JSON và lỗi UTF-8
                ra.append((d, None))
        return ra

    def xu_ly_dong_cut(self):
        """Xuống dòng cho dòng cuối còn thiếu; nếu dòng cuối bị cụt thì ghi thêm sự kiện báo."""
        dong = self._cac_dong()
        if not dong:
            return
        if not self.duong_dan.read_bytes().endswith(b"\n"):
            with open(self.duong_dan, "ab") as f:
                f.write(b"\n")
        if dong[-1][1] is None:
            self.ghi("nhat_ky", "dong_cut", sha256_dong=hashlib.sha256(dong[-1][0]).hexdigest(), so_byte=len(dong[-1][0]))

    def doc(self, phan):
        dong, ra = self._cac_dong(), []
        for i, (tho, s) in enumerate(dong):
            if s is None:
                sau = dong[i + 1][1] if i + 1 < len(dong) else None
                if not (sau and sau["su_kien"] == "dong_cut" and sau["sha256_dong"] == hashlib.sha256(tho).hexdigest()):
                    raise ValueError(f"{self.duong_dan}: dòng {i + 1} hỏng, phải xem lại bằng tay")
            elif s["phan"] == phan:
                ra.append(s)
        return ra

    def co(self, phan, su_kien):
        return any(d["su_kien"] == su_kien for d in self.doc(phan))


# ---------- Dự đoán ----------
def cac_mo_hinh(phan, ch, so_bai_hoc):
    """{tên cột: mô hình chưa fit} của một phần, đúng danh sách trong cấu hình."""
    m, c = ch["mo_hinh"], ch[phan]
    ra = {ma: MoHinhKhoa(m[ma]) for ma in c["mo_hinh"]}
    ra |= {f"{ma}_hoc_lai_T": MoHinhKhoa(m[ma], hoc_lai_T=True) for ma in c.get("hoc_lai_T", [])}
    ty_le = so_bai_hoc / ch["so_bai_chon_tham_so"]
    return ra | {f"{ma}_alpha_ty_le": MoHinhKhoa(m[ma] | {"alpha": m[ma]["alpha"] * ty_le}) for ma in c.get("alpha_ty_le", [])}


def du_doan(phan, ch, nguon):
    """(dự đoán từng bài, bảng mô tả cửa sổ và thời gian). Không tính chỉ số nào."""
    bang, mo_ta_cs = [], []
    for i, (Xh, yh, Xk, yk, mt) in enumerate(nguon.cua_so(phan, ch), 1):
        if len(set(Xh.index) & set(Xk.index)) or not (Xk.index.equals(yk.index) and Xk.index.equals(mt.index)):
            raise ValueError("Phần học và phần chấm giao nhau, hoặc sai thứ tự dòng")
        d = pd.DataFrame({"cua_so": i, "dong_csv": Xk.index, "y": yk.to_numpy(), "timedelta": mt["timedelta"].astype(int).to_numpy(),
                          "shares": mt["shares"].astype(int).to_numpy(), "chu_de": gop_one_hot(Xk, CHU_DE, "Khác").to_numpy(),
                          "ngay_dang": gop_one_hot(Xk, NGAY).to_numpy()})
        z, nhan = {}, {}
        for ma, m in cac_mo_hinh(phan, ch, len(Xh)).items():
            t0 = time.perf_counter()
            m.fit(Xh, yh)
            t1 = time.perf_counter()
            z[f"z_{ma}"] = m.log_odds(Xk)
            t2 = time.perf_counter()
            if np.isnan(z[f"z_{ma}"]).any():
                raise ValueError(f"{ma} cho NaN")
            nhan[f"nhan_{ma}"] = nhan_theo_tau(z[f"z_{ma}"], m.tau)
            mo_ta_cs.append({"cua_so": i, "mo_hinh": ma, "so_bai_hoc": len(Xh), "so_bai_cham": len(Xk),
                             "ty_le_popular_hoc": yh.mean(), "giay_fit": t1 - t0, "giay_du_doan": t2 - t1})
        bang.append(pd.concat([d, pd.DataFrame(z | nhan)], axis=1))
    return pd.concat(bang, ignore_index=True), pd.DataFrame(mo_ta_cs)


# ---------- Đánh giá từ file dự đoán ----------
def ten_mo_hinh(d):
    return [c[2:] for c in d if c.startswith("z_")]


def chi_so_mo_hinh(d, ma):
    """Mọi chỉ số của một mô hình; nhãn lấy từ file, không tính lại. M0 (z vô hạn) chỉ có chỉ số nhãn."""
    y, z, nhan = d["y"].to_numpy(), d[f"z_{ma}"].to_numpy(), d[f"nhan_{ma}"].to_numpy()
    c = chi_so(y, log_p_tu_log_odds(z), chi_nhan=bool(np.isinf(z).any()))
    # Chấm nhãn đã lưu: coi nhãn là xác suất 0 hoặc 1 với ngưỡng 0,5
    n = chi_so_nguong(y, log_p_tu_log_odds(np.where(nhan == 1, np.inf, -np.inf)), 0.5)
    return c | {k: n[k] for k in (*CHI_SO_NHAN, "f1_popular", "tp", "fp", "fn", "tn")}


def _thanh_phan(d, ma):
    lp = log_p_tu_log_odds(d[f"z_{ma}"].to_numpy())
    if np.isinf(d[f"z_{ma}"]).any():
        lp = np.full_like(lp, np.nan)  # M0 không có xác suất
    return thanh_phan(d["y"], d[f"nhan_{ma}"], lp[:, 1], lp[:, 0])


def bang_chi_so(d, ch, theo_ngay):
    """Chỉ số của mọi mô hình kèm khoảng tin cậy bootstrap 95%. theo_ngay: lấy lại mẫu cả ngày."""
    kd, ds = ch["kiem_dinh"], ten_mo_hinh(d)
    bs = bootstrap([_thanh_phan(d, m) for m in ds], kd["so_bootstrap"], np.random.default_rng([ch["seed"], 0]),
                   d["timedelta"] if theo_ngay else None)
    dong = []
    for ma, b in zip(ds, bs):
        c = chi_so_mo_hinh(d, ma)
        ktc = {}
        for cs in CHI_SO_BOOTSTRAP:
            ktc[f"{cs}_duoi"], ktc[f"{cs}_tren"] = khoang_tin_cay(b[cs], kd["muc_tin_cay"])
        dong.append({"mo_hinh": ma, "so_bai": len(d), "ty_le_popular": d["y"].mean()} |
                    {k: c[k] for k in (*CHI_SO_NHAN, "f1_popular", *CHI_SO_XAC_SUAT)} | ktc | {k: c[k] for k in ("tp", "fp", "fn", "tn")})
    return pd.DataFrame(dong)


def bang_cap(d, cap, ch, hat_giong, theo_ngay=False):
    """Hiệu b - a của Macro-F1 và Log Loss với khoảng tin cậy bootstrap theo cặp. Mô tả, không có p-value."""
    kd, dong = ch["kiem_dinh"], []
    for i, (a, b) in enumerate(cap):
        ba, bb = bootstrap([_thanh_phan(d, m) for m in (a, b)], kd["so_bootstrap"], np.random.default_rng([ch["seed"], hat_giong, i]),
                           d["timedelta"] if theo_ngay else None)
        ca, cb = chi_so_mo_hinh(d, a), chi_so_mo_hinh(d, b)
        o = {"a": a, "b": b}
        for cs in ("macro_f1", "log_loss"):
            duoi, tren = khoang_tin_cay(bb[cs] - ba[cs], kd["muc_tin_cay"])
            o |= {f"{cs}_a": ca[cs], f"{cs}_b": cb[cs], f"{cs}_hieu": cb[cs] - ca[cs], f"{cs}_duoi": duoi, f"{cs}_tren": tren}
        dong.append(o)
    return pd.DataFrame(dong)


def bang_kiem_dinh(d, ch):
    """Các cặp đã chỉ định: hiệu b - a, p hoán vị, p sau Holm, kết luận; kèm khoảng tin cậy bootstrap riêng."""
    kd, dong, y = ch["kiem_dinh"], [], d["y"].to_numpy()
    for i, c in enumerate(kd["cap"]):
        rng = np.random.default_rng([ch["seed"], 1, i])
        if c["chi_so"] == "macro_f1":
            hieu, p = hoan_vi_macro_f1(y, d[f"nhan_{c['a']}"], d[f"nhan_{c['b']}"], kd["so_hoan_vi"], rng)
        else:
            mat = [-_log_p_dung(d, m) for m in (c["a"], c["b"])]
            hieu, p = hoan_vi_trung_binh(*mat, kd["so_hoan_vi"], rng)
        dong.append({"a": c["a"], "b": c["b"], "chi_so": c["chi_so"], "hieu_b_tru_a": hieu, "p": p})
    ra = pd.DataFrame(dong)
    ra["p_holm"] = holm(ra["p"])
    ra["bac_bo"] = (ra["p_holm"] <= kd["muc_y_nghia"]).astype(int)
    ktc = bang_cap(d, [(c["a"], c["b"]) for c in kd["cap"]], ch, 2)
    for dau in ("a", "b", "duoi", "tren"):
        ra[{"a": "gia_tri_a", "b": "gia_tri_b"}.get(dau, f"ktc95_{dau}")] = [
            r[f"{cs}_{dau}"] for (_, r), cs in zip(ktc.iterrows(), ra["chi_so"])]
    return ra


def _log_p_dung(d, ma):
    """log P(lớp đúng) của từng bài."""
    lp = log_p_tu_log_odds(d[f"z_{ma}"].to_numpy())
    return lp[np.arange(len(d)), d["y"].to_numpy()]


def bang_phan_tich_loi(d, ch):
    """Chỉ số theo từng nhóm bài đã chỉ định trước: chủ đề, ngày đăng, vùng shares sát ngưỡng gán nhãn."""
    pt = ch["phan_tich_loi"]
    duoi, tren = pt["vung_shares"]
    d = d.assign(vung_shares=np.where(d["shares"].between(duoi, tren), f"{duoi}-{tren}", "ngoài vùng"))
    dong = []
    for ma in pt["mo_hinh"]:
        for nhom in pt["nhom"]:
            for ten, g in d.groupby(nhom):
                c = chi_so_mo_hinh(g, ma)
                dong.append({"mo_hinh": ma, "nhom": nhom, "gia_tri": ten, "so_bai": len(g), "ty_le_popular": g["y"].mean(),
                             "ty_le_doan_popular": g[f"nhan_{ma}"].mean()} |
                            {k: c[k] for k in ("accuracy", "macro_f1", "log_loss", "roc_auc")})
    return pd.DataFrame(dong)


def bang_tu_tin_sai(d, ch):
    """(tỷ lệ sai trong các bài mô hình tự tin, 30 bài đoán sai tự tin nhất của mô hình cuối)."""
    pt, dong = ch["phan_tich_loi"], []
    p = {m: np.exp(log_p_tu_log_odds(d[f"z_{m}"].to_numpy())).max(axis=1) for m in pt["mo_hinh"]}
    for ma in pt["mo_hinh"]:
        chon, sai = p[ma] >= pt["nguong_tu_tin"], (d[f"nhan_{ma}"] != d["y"]).to_numpy()
        dong.append({"mo_hinh": ma, "nguong": pt["nguong_tu_tin"], "so_bai_tu_tin": int(chon.sum()),
                     "so_bai_sai": int((chon & sai).sum()), "ty_le_sai": sai[chon].mean() if chon.any() else np.nan,
                     "do_tu_tin_trung_binh": p[ma][chon].mean() if chon.any() else np.nan})
    cuoi = ch["mo_hinh_cuoi"]["ma"]
    q = pd.Series(p.get(cuoi, np.exp(log_p_tu_log_odds(d[f"z_{cuoi}"].to_numpy())).max(axis=1)), index=d.index)
    sai = d[d[f"nhan_{cuoi}"] != d["y"]].assign(do_tu_tin=q)
    return pd.DataFrame(dong), sai.nlargest(30, "do_tu_tin")[COT_MO_TA + ["do_tu_tin"]]


def danh_gia(phan, ch, d):
    """{tên file: bảng} tính CHỈ từ file dự đoán d."""
    theo_ngay = ch[phan]["bootstrap_khoi"] == "ngày"
    ra = {"chi_so.csv": bang_chi_so(d, ch, theo_ngay)}
    if phan == "test":
        tt, sai = bang_tu_tin_sai(d, ch)
        return ra | {"kiem_dinh.csv": bang_kiem_dinh(d, ch),
                     "ablation.csv": bang_cap(d, [(c["a"], c["b"]) for c in ch["ablation"]], ch, 3),
                     "phan_tich_loi.csv": bang_phan_tich_loi(d, ch), "tu_tin.csv": tt, "sai_tu_tin_nhat.csv": sai}
    cuoi = ch["mo_hinh_cuoi"]["ma"]
    cap = [(m, cuoi) for m in ten_mo_hinh(d) if m != cuoi]
    ra["hieu_voi_mo_hinh_cuoi.csv"] = bang_cap(d, cap, ch, 4, theo_ngay)
    cs = [{"cua_so": k, "mo_hinh": m, "so_bai": len(g), "so_ngay": g["timedelta"].nunique(),
           "timedelta_lon_nhat": g["timedelta"].max(), "timedelta_nho_nhat": g["timedelta"].min(), "ty_le_popular": g["y"].mean()} |
          {c: v for c, v in chi_so_mo_hinh(g, m).items() if c in ("macro_f1", "accuracy", *CHI_SO_XAC_SUAT)}
          for k, g in d.groupby("cua_so") for m in ten_mo_hinh(d)]
    ra["chi_so_cua_so.csv"] = pd.DataFrame(cs)
    if phan == "t1":
        g = ra["chi_so_cua_so.csv"].groupby("mo_hinh", sort=False)[["macro_f1", "accuracy", *CHI_SO_XAC_SUAT]]
        ra["tong_hop_cua_so.csv"] = g.agg(["mean", "std"]).set_axis(
            [f"{c}_{t}" for c in ("macro_f1", "accuracy", *CHI_SO_XAC_SUAT) for t in ("trung_binh", "do_lech_chuan")], axis=1).reset_index()
    return ra


# ---------- Điều khiển ----------
def sha256_file(f):
    return hashlib.sha256(f.read_bytes()).hexdigest()


def kiem_tra_duoc_chay(phan, nk, thu_muc, ly_do):
    """Trả về True nếu cần học và dự đoán, False nếu chỉ còn bước đánh giá từ file dự đoán đã có."""
    truoc = THU_TU[:THU_TU.index(phan)]
    if thieu := [p for p in truoc if not nk.co(p, "xong")]:
        raise PermissionError(f"Sai thứ tự: phải chấm xong {thieu} trước {phan!r}")
    if nk.co(phan, "xong"):
        raise PermissionError(f"Phần {phan!r} đã chấm xong; mỗi phần chỉ chấm đúng một lần")
    f = thu_muc / "du_doan.csv"
    ghi = [d for d in nk.doc(phan) if d["su_kien"] == "da_ghi_du_doan"]
    if ghi or f.exists():
        if not f.exists():
            raise PermissionError(f"Nhật ký ghi đã có dự đoán của {phan!r} nhưng file không còn; không chấm lại")
        if not ghi:
            # Chỉ hợp lệ khi máy tắt giữa lúc đổi tên file và lúc ghi nhật ký: sự kiện gần nhất là bat_dau
            su_kien = nk.doc(phan)
            if not su_kien or su_kien[-1]["su_kien"] != "bat_dau":
                raise PermissionError(f"Có {f} nhưng nhật ký không ghi lần chạy nào tạo ra nó")
            nk.ghi(phan, "da_ghi_du_doan", bo_sung="nhật ký thiếu dòng này, ghi lại từ file", sha256=sha256_file(f))
        elif sha256_file(f) != ghi[-1]["sha256"]:
            raise PermissionError(f"{f} khác SHA-256 trong nhật ký")
        return False
    if nk.co(phan, "bat_dau") and not ly_do:
        raise PermissionError(f"Lần chạy {phan!r} trước dừng giữa chừng, chưa ghi dự đoán. Xem nhật ký; muốn chạy lại "
                              "thì thêm --chay-lai \"lý do\"")
    return True


def chay_phan(phan, ch, nguon, goc_kq, ten_thu_muc=None, ly_do=None, kho=False, boi_canh=None):
    """Chạy trọn một phần theo trình tự ở đầu file. Trả về {tên file: bảng}."""
    nk, thu_muc = NhatKy(goc_kq / "nhat_ky_chay.jsonl"), goc_kq / (ten_thu_muc or phan)
    nk.xu_ly_dong_cut()
    can_du_doan = kiem_tra_duoc_chay(phan, nk, thu_muc, ly_do)
    danh_dau = (lambda b: b.assign(ghi_chu="CHẠY KHÔ")) if kho else (lambda b: b)
    thu_muc.mkdir(parents=True, exist_ok=True)
    f = thu_muc / "du_doan.csv"
    try:
        if can_du_doan:
            nk.ghi(phan, "bat_dau", chay_kho=kho, ly_do_chay_lai=ly_do, **(boi_canh or {}))
            d, mo_ta = du_doan(phan, ch, nguon)
            ghi_csv(danh_dau(mo_ta), thu_muc / "mo_ta_va_thoi_gian.csv")
            tam = thu_muc / "du_doan.csv.tam"
            ghi_csv(d, tam)
            os.replace(tam, f)  # đổi tên là một thao tác trọn vẹn: hoặc có đủ file, hoặc chưa có
            nk.ghi(phan, "da_ghi_du_doan", so_dong=len(d), sha256=sha256_file(f))
        else:
            nk.ghi(phan, "danh_gia_tu_file_co_san", sha256=sha256_file(f))
        # Đọc lại từ file, kể cả ở lần chạy thường: chỉ số luôn ứng với đúng những gì đã lưu
        d = pd.read_csv(f)
        ra = danh_gia(phan, ch, d)
        for ten, b in ra.items():
            ghi_csv(danh_dau(b), thu_muc / ten)
    except BaseException as e:
        nk.ghi(phan, "loi", loai=type(e).__name__, noi_dung=str(e)[:500])
        raise
    nk.ghi(phan, "xong", file=sorted(ra))
    return ra


def ma_tag(goc=GOC_REPO, ten=TAG_KHOA):
    """Mã object của tag, để ghi vào nhật ký; None nếu không đọc được."""
    git = goc / ".git"
    f = git / "refs" / "tags" / ten
    if f.is_file():
        return f.read_text().strip()
    if (git / "packed-refs").is_file():
        for d in (git / "packed-refs").read_text().splitlines():
            if d.endswith(f" refs/tags/{ten}"):
                return d.split()[0]
    return None


def chay_that(phan, ly_do=None, goc=GOC_REPO, nguon=None):
    """Chấm thật: cấu hình chỉ lấy từ configs/ sau khi qua mọi kiểm tra khóa. nguon chỉ thay trong kiểm tra tự động."""
    ch = doc_cau_hinh_khoa(goc)
    ke = ten_manifest_hien_hanh(goc)
    boi_canh = {"tag": ma_tag(goc), "ban_ke": ke, "sha256_manifest": sha256_van_ban(goc / "configs" / ke),
                **({"tag_bo_sung": ma_tag(goc, TAG_BO_SUNG)} if ke == TEN_BO_SUNG else {}),
                "python": platform.python_version(), "numpy": np.__version__}
    return chay_phan(phan, ch, nguon or NguonThat(True), goc / "results" / THU_MUC_THAT.name, ly_do=ly_do, boi_canh=boi_canh)


def chay_kho(ch, nguon, goc_kq, giu_du_doan=False):
    """Cả ba phần trên dữ liệu giả. Xóa kết quả chạy khô cũ; xóa file dự đoán lớn sau khi xong, trừ khi giu_du_doan."""
    (goc_kq / "nhat_ky_chay.jsonl").unlink(missing_ok=True)
    ra = {}
    for phan in THU_TU:
        shutil.rmtree(goc_kq / f"{phan}_gia", ignore_errors=True)
        ra[phan] = chay_phan(phan, ch, nguon, goc_kq, f"{phan}_gia", kho=True)
        if not giu_du_doan:
            (goc_kq / f"{phan}_gia" / "du_doan.csv").unlink()
    (goc_kq / "DOC_TRUOC.txt").write_text(
        "CHẠY KHÔ, KHÔNG PHẢI KẾT QUẢ. Mọi bài đều thuộc tập huấn luyện; test giả là fold 5.\n"
        "Tham số trong khoa_nhap.json học trên toàn train, gồm cả fold 5, nên các chỉ số ở đây lạc quan.\n"
        "Chỉ dùng để kiểm tra chương trình chấm chạy trọn vẹn và đúng định dạng.\n", encoding="utf-8", newline="\n")
    return ra


def main(argv=None):
    p = them_tham_so_phan(argparse.ArgumentParser(description="Chấm theo cấu hình khóa"))
    p.add_argument("--chay-kho", action="store_true", help="chạy thử trên train với cấu hình nháp")
    p.add_argument("--chay-lai", metavar="LÝ_DO", help="chạy lại sau khi lần trước lỗi trước khi ghi dự đoán")
    p.add_argument("--thu-muc", type=Path, help="chỉ cho chạy khô: ghi vào thư mục này và giữ file dự đoán")
    a = p.parse_args(argv)
    if a.thu_muc and (not a.chay_kho or a.thu_muc.resolve().is_relative_to(THU_MUC_THAT.parent)):
        raise SystemExit("--thu-muc chỉ dùng với --chay-kho và phải nằm ngoài results/.")
    if a.chay_kho:
        if a.phan != "train":
            raise SystemExit("Chạy khô chỉ dùng train.")
        ch = json.loads((THU_MUC_KHO / "khoa_nhap.json").read_text(encoding="utf-8"))
        X, y = doc_phan("train")
        ra = chay_kho(ch, NguonKho(X, y, doc_mo_ta("train"), doc_fold()[-1]), a.thu_muc or THU_MUC_KHO, a.thu_muc is not None)
        print({k: list(v) for k, v in ra.items()})
        return
    if a.phan == "train":
        raise SystemExit("Chọn phần để chấm, hoặc dùng --chay-kho.")
    for ten, b in chay_that(a.phan, a.chay_lai).items():
        print(f"--- {ten}\n{b.round(4).to_string(index=False)}")


if __name__ == "__main__":
    main()
