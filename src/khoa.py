"""Sinh cấu hình khóa: tham số của mọi mô hình, học trên toàn train theo quy tắc đã định trước (ngày 20).

Bản nháp (mặc định): results/chay_kho/khoa_nhap.json, để chạy khô và để đối chiếu.
Bản thật (--that): configs/khoa.json và configs/khoa_manifest.json. Từ chối nếu file đã có hoặc repo đã có tag.
Sau --that phải commit rồi gắn tag khoa-cau-hinh; từ đó không sửa src/ và configs/ nữa.

Chỉ khi phát hiện lỗi mã sau khi khóa: --bo-sung "lý do" sinh configs/khoa_manifest_2.json cho mã đã sửa, không
đụng tới khoa.json; xem README.

Chạy: docker compose run --rm lab python src/khoa.py [--that | --bo-sung "lý do"]   (sau run_optimization.py)
"""

import argparse
import json


from calibration import Isotonic, Platt, Temperature
from data import GOC_REPO, SHA256_CSV
from evaluation import chay_cv, chon_cau_hinh, doc_train_cv, gop
from feature_selection import QuyTrinhChonBien
from locked_config import (TAG_BO_SUNG, TEN_BO_SUNG, TEN_KHOA, TEN_MANIFEST, khac_manifest, sha256_van_ban,
                           tinh_manifest)
from mixed_nb import NGUONG_LAP
from optimization import TRONG_KHOANG, brent_co_chan
from run_ablation import CAC_K
from run_categorical import CAU_HINH
from run_nested_cv import hoc_quy_trinh
from run_optimization import MIEN, MucTieuAlpha, MucTieuVarSmoothing, tim
from split import SEED, SHA256_CHIA, TAG_KHOA, co_tag_khoa

THU_MUC_NHAP = GOC_REPO / "results" / "chay_kho"

# Sáu cặp đã chỉ định ở đề cương 5.5: (a, b, chỉ số). Hiệu báo cáo là b - a.
CAP_KIEM_DINH = [("M1b", "M3", "macro_f1"), ("M3", "M6", "macro_f1"), ("M6_10", "M11", "macro_f1"),
                 ("M6", "M7", "log_loss"), ("M7", "M10", "log_loss"), ("M9_05", "M9", "macro_f1")]
# Đóng góp từng thành phần trên test: chỉ mô tả kèm khoảng tin cậy bootstrap, không kiểm định
CAP_ABLATION = [("M1", "M1b"), ("M1b", "M2"), ("M1b", "M3"), ("M3", "M4"), ("M5", "M6_10"), ("M6", "M6_10"),
                ("M6", "M10"), ("M10", "M10b"), ("M10", "M10c"), ("M7", "M8"), ("M6_10", "M10_10"), ("M7_10", "M10_10"),
                ("M10_10", "M9"), ("M11", "M9"), ("M9", "M12"), ("M9", "M13")]
# Phân tích phụ của T1, T2: học lại T trong phần học; hoặc co alpha theo cỡ phần học, vì tác động của alpha phụ
# thuộc tỷ số alpha / số bài
PHU_T1_T2 = {"hoc_lai_T": ["M10", "M9"], "alpha_ty_le": ["M7"]}
MO_HINH_T1_T2 = ["M1", "M3", "M6", "M7", "M10", "M12", "M9"]


def alpha_toi_uu(J, mien):
    k, (t, _, _), _ = tim(J, mien, brent_co_chan)
    if k.trang_thai != TRONG_KHOANG:
        raise RuntimeError(f"Không tìm được cực tiểu trong khoảng: {k.trang_thai}")
    return float(10 ** t)


def ef(so_khoang, alpha=1.0, hieu_chinh=None, tau=0.5, kieu="equal_frequency", **them):
    return {"loai": "categorical", "kieu": kieu, "so_khoang": so_khoang, "alpha": alpha, **them,
            "hieu_chinh": hieu_chinh, "tau": tau}


def cac_hieu_chinh(z, y):
    """Tham số của ba cách hiệu chỉnh, học trên dự đoán ngoài fold z của toàn train."""
    t, p, i = Temperature().fit(z, y), Platt().fit(z, y), Isotonic().fit(z, y)
    return {"temperature": {"cach": "temperature", "T": float(t.T_)},
            "platt": {"cach": "platt", "A": float(p.A_), "B": float(p.B_)},
            "isotonic": {"cach": "isotonic", "moc_z": i.moc_z_.tolist(), "moc_p": i.moc_p_.tolist()}}


def tao_cau_hinh(X, y, cac_fold, ban_nhap):
    """Toàn bộ nội dung khoa.json. Chỉ dùng train."""
    q, yv = hoc_quy_trinh(X, y, cac_fold), y.to_numpy()
    # Nhánh Categorical cho M6, M7, M8, M10 chọn trên Log Loss TRƯỚC hiệu chỉnh; M5 cũng theo quy tắc đó
    truoc = q.bang.assign(log_loss=q.bang["log_loss_truoc_hieu_chinh"])
    chon = lambda ma: chon_cau_hinh(truoc[truoc["cau_hinh"].isin(ma)])[0]  # noqa: E731
    nhanh = chon(list(CAU_HINH))
    kieu, b = CAU_HINH[nhanh]
    if kieu != "equal_frequency":
        raise RuntimeError(f"Nhánh Categorical được chọn là {nhanh}: mã M6 của cấu hình khóa cần equal-frequency")
    b5 = CAU_HINH[chon([m for m in CAU_HINH if m.startswith("M5")])][1]
    a7 = alpha_toi_uu(MucTieuAlpha(X, y, cac_fold, "equal_frequency", b), MIEN["alpha"])
    a7_10 = alpha_toi_uu(MucTieuAlpha(X, y, cac_fold, "equal_frequency", 10), MIEN["alpha"])
    vs = alpha_toi_uu(MucTieuVarSmoothing(X, y, cac_fold), MIEN["var_smoothing"])
    m8 = gop({k: chay_cv(X, y, cac_fold, lambda: QuyTrinhChonBien(k, "equal_frequency", b, a7, "mi")) for k in CAC_K})
    k8 = int(chon_cau_hinh(m8)[0])
    hc, hc10 = cac_hieu_chinh(q.z[nhanh], yv), cac_hieu_chinh(q.z["M6_10"], yv)

    gauss = lambda t, s=1e-9: {"loai": "gaussian", "tien_xu_ly": t, "var_smoothing": s, "hieu_chinh": None, "tau": 0.5}  # noqa: E731
    hon_hop = {"loai": "hon_hop", "alpha": 1.0, "var_smoothing": 1e-9, "so_khoang": 10, "nguong_lap": NGUONG_LAP,
               "hieu_chinh": None, "tau": 0.5}
    cuoi = {"M3": gauss("yeo_johnson"), "M11": hon_hop}.get(q.ma) or ef(CAU_HINH[q.ma][1], kieu=CAU_HINH[q.ma][0])
    cuoi = cuoi | {"hieu_chinh": {"cach": "temperature", "T": float(q.T)}}
    mo_hinh = {
        "M0": {"loai": "lop_da_so", "hieu_chinh": None, "tau": 0.5},
        "M0b": {"loai": "xac_suat_co_dinh", "hieu_chinh": None, "tau": 0.5},
        "M1": gauss("goc"), "M1b": gauss("chuan_hoa"), "M2": gauss("log1p"), "M3": gauss("yeo_johnson"),
        "M4": gauss("yeo_johnson", vs), "M5": ef(b5, kieu="equal_width"), "M6": ef(b), "M7": ef(b, a7),
        "M8": ef(b, a7, chon_bien={"cach": "mi", "k": k8}), "M9": cuoi | {"tau": q.tau}, "M9_05": cuoi,
        "M10": ef(b, hieu_chinh=hc["temperature"]), "M10b": ef(b, hieu_chinh=hc["platt"]),
        "M10c": ef(b, hieu_chinh=hc["isotonic"]), "M11": hon_hop,
        "M12": {"loai": "logistic", "tien_xu_ly": "log1p", "C": 1.0, "so_vong": 2000, "hieu_chinh": None, "tau": 0.5},
        "M13": {"loai": "rung_ngau_nhien", "tien_xu_ly": "goc", "so_cay": 300, "mau_moi_la": 5, "seed": SEED,
                "hieu_chinh": None, "tau": 0.5},
        "M6_10": ef(10), "M7_10": ef(10, a7_10), "M10_10": ef(10, hieu_chinh=hc10["temperature"]),
        "M10b_10": ef(10, hieu_chinh=hc10["platt"]), "M10c_10": ef(10, hieu_chinh=hc10["isotonic"])}
    return {
        "ban_nhap": ban_nhap, "seed": SEED, "sha256_csv": SHA256_CSV, "sha256_chia": SHA256_CHIA,
        "bo_dac_trung": "FS0", "nhanh_categorical": nhanh, "mo_hinh_cuoi": {"ma": "M9", "nen": q.ma},
        "mo_hinh": mo_hinh,
        "test": {"hoc": "toàn bộ train", "cham": "test ngẫu nhiên", "mo_hinh": list(mo_hinh), "bootstrap_khoi": "bài"},
        "t1": {"hoc": "khối 1..k", "cham": "khối k+1", "so_khoi": 6, "mo_hinh": MO_HINH_T1_T2, **PHU_T1_T2,
               "bootstrap_khoi": "ngày", "so_chinh": "gộp dự đoán của mọi cửa sổ (chi_so.csv)",
               "so_phu": "trung bình và độ lệch chuẩn giữa các cửa sổ (tong_hop_cua_so.csv)"},
        "t2": {"hoc": "toàn bộ bài cũ", "cham": "bài mới", "mo_hinh": MO_HINH_T1_T2, **PHU_T1_T2,
               "bootstrap_khoi": "ngày"},
        "so_bai_chon_tham_so": len(y),
        "kiem_dinh": {"cap": [{"a": a, "b": c, "chi_so": cs} for a, c, cs in CAP_KIEM_DINH], "so_hoan_vi": 10_000,
                      "hai_phia": True, "hieu_chinh_boi": "holm", "muc_y_nghia": 0.05, "so_bootstrap": 1_000,
                      "muc_tin_cay": 0.95},
        "ablation": [{"a": a, "b": c} for a, c in CAP_ABLATION],
        "phan_tich_loi": {"mo_hinh": ["M9", "M3", "M12", "M13"], "nhom": ["chu_de", "ngay_dang", "vung_shares"],
                          "vung_shares": [1200, 1600], "nguong_tu_tin": 0.8}}


def ghi_json(noi_dung, duong_dan):
    duong_dan.parent.mkdir(parents=True, exist_ok=True)
    duong_dan.write_text(json.dumps(noi_dung, ensure_ascii=False, indent=1) + "\n", encoding="utf-8", newline="\n")


def kiem_tra_truoc_khi_khoa(goc=GOC_REPO):
    if co_tag_khoa(goc):
        raise SystemExit(f"DỪNG: repo đã có tag '{TAG_KHOA}', không được sinh lại cấu hình.")
    co = [t for t in (TEN_KHOA, TEN_MANIFEST) if (goc / "configs" / t).exists()]
    if co:
        raise SystemExit(f"DỪNG: đã có {co} trong configs/, không ghi đè.")


def lap_ban_ke_bo_sung(ly_do, goc=GOC_REPO):
    """Ghi bản kê thứ hai cho mã đã sửa lỗi sau khi khóa. Trả về danh sách file khác bản gốc."""
    if not co_tag_khoa(goc):
        raise SystemExit("DỪNG: chưa khóa thì không cần bản kê bổ sung.")
    if (goc / "configs" / TEN_BO_SUNG).exists() or co_tag_khoa(goc, TAG_BO_SUNG):
        raise SystemExit(f"DỪNG: đã có bản kê bổ sung hoặc tag '{TAG_BO_SUNG}', không ghi đè.")
    khac = khac_manifest(goc)
    if not ly_do.strip() or not khac:
        raise SystemExit("DỪNG: cần nêu lý do, và phải có file đã sửa so với bản gốc.")
    if cam := [f for f in khac if f.startswith("configs/")]:
        raise SystemExit(f"DỪNG: chỉ được sửa mã, không được đổi cấu hình: {cam}")
    ghi_json({"ly_do": ly_do, "khac_ban_goc": khac, "sha256_manifest_goc": sha256_van_ban(goc / "configs" / TEN_MANIFEST),
              "sha256": tinh_manifest(goc)}, goc / "configs" / TEN_BO_SUNG)
    return khac


def main(argv=None):
    p = argparse.ArgumentParser(description="Sinh cấu hình khóa")
    p.add_argument("--that", action="store_true", help="ghi configs/khoa.json và bản kê; mặc định chỉ ghi bản nháp")
    p.add_argument("--bo-sung", metavar="LÝ_DO", help="lập bản kê thứ hai sau khi sửa lỗi mã của bản đã khóa")
    a = p.parse_args(argv)
    if a.bo_sung is not None:
        print(f"Đã ghi configs/{TEN_BO_SUNG}. Commit rồi gắn tag '{TAG_BO_SUNG}'. Khác bản gốc:", lap_ban_ke_bo_sung(a.bo_sung))
        return
    that = a.that
    if that:
        kiem_tra_truoc_khi_khoa()
    ch = tao_cau_hinh(*doc_train_cv("Khóa cấu hình", []), ban_nhap=not that)
    if that:
        ghi_json(ch, GOC_REPO / "configs" / TEN_KHOA)
        ghi_json({"ghi_chu": "SHA-256 sau khi đưa CRLF về LF", "sha256": tinh_manifest()}, GOC_REPO / "configs" / TEN_MANIFEST)
        nhap = THU_MUC_NHAP / "khoa_nhap.json"
        if nhap.is_file() and json.loads(nhap.read_text(encoding="utf-8")) | {"ban_nhap": False} != ch:
            print("CẢNH BÁO: khác bản nháp trong results/chay_kho/. Xem lại trước khi commit.")
    else:
        ghi_json(ch, THU_MUC_NHAP / "khoa_nhap.json")
    for ma, m in ch["mo_hinh"].items():
        h = m["hieu_chinh"]
        gon = h and {k: v if not isinstance(v, list) else f"{len(v)} mốc" for k, v in h.items()}
        print(f"{ma:8} {m | {'hieu_chinh': gon}}")
    print("Mô hình cuối:", ch["mo_hinh_cuoi"], "| nhánh Categorical:", ch["nhanh_categorical"])


if __name__ == "__main__":
    main()
