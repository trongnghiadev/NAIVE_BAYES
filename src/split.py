"""Chia dữ liệu theo hai giao thức đã khóa (đề cương 3.4) và cửa đọc dữ liệu duy nhất.

Ba file trong configs/, cột dong_csv là số thứ tự dòng dữ liệu trong CSV gốc, đếm từ 0:

* chia_ngau_nhien.csv (dong_csv, tap): phân tầng 80/20, seed 42. Các dòng train rồi test,
  theo ĐÚNG THỨ TỰ train_test_split trả về.
* fold.csv (dong_csv, fold): fold 0-4 của từng bài train, cùng thứ tự với phần train ở trên.
* chia_thoi_gian.csv (dong_csv, timedelta, tap): từ bài cũ nhất đến mới nhất; tap = "cu" khi
  timedelta > 132, còn lại "moi". Cột timedelta để T1 cắt cửa sổ mà không tách bài cùng ngày.

Thứ tự hàng của train là một phần của giao thức: StratifiedKFold(shuffle=True) gán fold theo vị
trí hàng, nên sắp lại hàng rồi chia lại sẽ ra 5 fold khác dù cùng seed. Vì vậy doc_phan("train")
giữ nguyên thứ tự này, và mã khác đọc fold từ file chứ không tự chia lại.

Mã huấn luyện và đánh giá chỉ lấy dữ liệu qua doc_phan. Khóa này ngăn dùng nhầm, không ngăn
được người cố ý đọc thẳng CSV.

Chạy: docker compose run --rm lab python src/split.py
Sinh: ba file trên và results/chia_du_lieu/thong_ke.csv
"""

import argparse
import hashlib
import io
import re

import pandas as pd
from sklearn.model_selection import StratifiedKFold, train_test_split

from data import GOC_REPO, doc_sach, gan_nhan, ghi_csv, tach_dac_trung

SEED = 42
TY_LE_TEST = 0.2
SO_FOLD = 5
MOC_THOI_GIAN = 132
TAG_KHOA = "khoa-cau-hinh"
THU_MUC_CHIA = GOC_REPO / "configs"
THU_MUC_KET_QUA = GOC_REPO / "results" / "chia_du_lieu"
NGAY_THU_THAP = pd.Timestamp("2015-01-08")  # theo file .names

# Mã băm của ba file chia đã khóa ở ngày 3. Không sửa: đổi mã nghĩa là đổi giao thức.
SHA256_CHIA = {
    "chia_ngau_nhien.csv": "76e2493382e79c748b775e343ceaa4ab47836958c7fc374985719e634774b959",
    "chia_thoi_gian.csv": "6332cda2504fb977606568b30e59b71e02670fad32787b48c42a403ec003a952",
    "fold.csv": "1eb447df352a9c8568ed3c6e210db8d38b73423ccaee637415ca08891271d8aa",
}

# phần -> (file chia, giá trị cột tap). t1: bài cũ, dùng cho CV cửa sổ mở rộng; t2: bài mới.
PHAN = {
    "train": ("chia_ngau_nhien.csv", "train"),
    "test": ("chia_ngau_nhien.csv", "test"),
    "t1": ("chia_thoi_gian.csv", "cu"),
    "t2": ("chia_thoi_gian.csv", "moi"),
}


# ---------- Tạo file chia ----------
def chia_ngau_nhien(sach):
    """Chia 80/20 phân tầng theo nhãn, trả về các dòng train rồi các dòng test."""
    train, test = train_test_split(
        sach.index.to_numpy(), test_size=TY_LE_TEST, stratify=gan_nhan(sach), random_state=SEED)
    return pd.concat([pd.DataFrame({"dong_csv": train, "tap": "train"}),
                      pd.DataFrame({"dong_csv": test, "tap": "test"})], ignore_index=True)


def chia_fold(sach, ngau_nhien):
    """Gán mỗi bài train vào đúng một fold kiểm định; phần học của fold k là các bài có fold khác k."""
    dong = ngau_nhien.loc[ngau_nhien["tap"] == "train", "dong_csv"].to_numpy()
    y = gan_nhan(sach).loc[dong].to_numpy()
    bang = pd.DataFrame({"dong_csv": dong, "fold": -1})
    bo_chia = StratifiedKFold(SO_FOLD, shuffle=True, random_state=SEED)
    for k, (_, kiem_dinh) in enumerate(bo_chia.split(dong, y)):
        bang.loc[kiem_dinh, "fold"] = k
    return bang


def chia_thoi_gian(sach):
    """Bài cũ trước, bài mới sau; trong cùng ngày giữ thứ tự dòng CSV (sắp xếp ổn định)."""
    ngay = sach["timedelta"].astype(int).sort_values(ascending=False, kind="stable")
    return pd.DataFrame({
        "dong_csv": ngay.index, "timedelta": ngay.to_numpy(),
        "tap": ["cu" if t > MOC_THOI_GIAN else "moi" for t in ngay]})


def tao_file_chia(sach):
    """Trả về {tên file: nội dung bytes}, chưa ghi ra đĩa."""
    ngau_nhien = chia_ngau_nhien(sach)
    bang = {"chia_ngau_nhien.csv": ngau_nhien, "chia_thoi_gian.csv": chia_thoi_gian(sach),
            "fold.csv": chia_fold(sach, ngau_nhien)}
    ket_qua = {}
    for ten, b in bang.items():
        dem = io.BytesIO()
        ghi_csv(b, dem)
        ket_qua[ten] = dem.getvalue()
    return ket_qua


def thong_ke_chia(sach):
    """Bảng (chi_tieu, gia_tri): mọi số liệu dùng trong report/03. Về test chỉ có số lượng bài."""
    y = gan_nhan(sach)
    ngau_nhien, thoi_gian = chia_ngau_nhien(sach), chia_thoi_gian(sach)
    nhom = {t: b["dong_csv"] for t, b in [*ngau_nhien.groupby("tap"), *thoi_gian.groupby("tap")]}
    dong = {f"so_bai_{t}": len(nhom[t]) for t in ("train", "test", "cu", "moi")}
    dong["so_bai_test_trong_phan_cu"] = int(nhom["test"].isin(nhom["cu"]).sum())
    dong["so_bai_moi_trong_train"] = int(nhom["moi"].isin(nhom["train"]).sum())
    for k, n in chia_fold(sach, ngau_nhien)["fold"].value_counts().sort_index().items():
        dong[f"so_bai_fold_{k}"] = n
    dong["ty_le_popular_chung"] = round(y.mean(), 6)
    for t in ("train", "cu", "moi"):
        dong[f"ty_le_popular_{t}"] = round(y.loc[nhom[t]].mean(), 6)

    # Hai cách biết ngày đăng: ngày trong url và NGAY_THU_THAP - timedelta
    ngay_url = pd.to_datetime(sach["url"].str.extract(r"/(\d{4}/\d{2}/\d{2})/")[0], format="%Y/%m/%d")
    ngay_td = NGAY_THU_THAP - pd.to_timedelta(sach["timedelta"], unit="D")
    lech = (ngay_td - ngay_url).dt.days
    dong["ngay_url_lech_nho_nhat"], dong["ngay_url_lech_lon_nhat"] = lech.min(), lech.max()
    dong["so_bai_lech_ngay_url"] = int((lech != 0).sum())
    dong["ty_le_lech_ngay_url"] = round((lech != 0).mean(), 6)
    thu = sach.filter(regex="^weekday_is_").to_numpy().argmax(axis=1)  # 0 = Thứ Hai
    dong["ty_le_thu_khop_timedelta"] = round((ngay_td.dt.day_of_week == thu).mean(), 6)
    dong["ty_le_thu_khop_url"] = round((ngay_url.dt.day_of_week == thu).mean(), 6)
    dem = pd.crosstab(ngay_url, sach["timedelta"] > MOC_THOI_GIAN)
    for ngay, d in dem[(dem > 0).all(axis=1)].iterrows():
        dong[f"ngay_url_{ngay:%Y-%m-%d}_so_bai_cu"] = d[True]
        dong[f"ngay_url_{ngay:%Y-%m-%d}_so_bai_moi"] = d[False]
    return pd.DataFrame({"chi_tieu": list(dong), "gia_tri": [str(v) for v in dong.values()]})


# ---------- Khóa tập test ----------
def co_tag_khoa(goc_repo=None, ten=TAG_KHOA):
    """Repo có tag ten (mặc định khoa-cau-hinh) không? Đọc thẳng .git vì image không cài lệnh git.

    Tag nằm ở file riêng .git/refs/tags/<tên>, hoặc trong .git/packed-refs sau khi git dọn
    refs. Không đọc được hoặc nội dung lạ thì coi như CHƯA có tag.
    """
    git = (goc_repo or GOC_REPO) / ".git"
    try:
        if re.fullmatch(r"[0-9a-f]{40,64}", (git / "refs" / "tags" / ten).read_text().strip()):
            return True
    except (OSError, UnicodeDecodeError):
        pass
    try:
        dong = (git / "packed-refs").read_text().splitlines()
    except (OSError, UnicodeDecodeError):
        return False
    return any(re.fullmatch(rf"[0-9a-f]{{40,64}} refs/tags/{ten}", d.strip()) for d in dong)


def kiem_tra_quyen(phan, cho_phep_test=False):
    """Phần nào khác train đều cần ĐỦ hai điều kiện; thiếu một thì báo PermissionError.

    t1 cũng bị khóa: phần bài cũ chứa 6.365 bài của tập test ngẫu nhiên.
    """
    if phan not in PHAN:
        raise ValueError(f"Phần không hợp lệ: {phan!r}; chọn một trong {list(PHAN)}")
    if phan == "train":
        return
    if cho_phep_test is not True:
        raise PermissionError(f"Phần {phan!r} bị khóa: chưa truyền cho_phep_test=True")
    if not co_tag_khoa():
        raise PermissionError(f"Phần {phan!r} bị khóa: repo chưa có tag '{TAG_KHOA}'")


# ---------- Đọc ----------
def doc_file_chia(ten):
    """Đọc một file chia sau khi kiểm tra SHA-256; file bị sửa thì dừng ngay."""
    noi_dung = (THU_MUC_CHIA / ten).read_bytes()
    if hashlib.sha256(noi_dung).hexdigest() != SHA256_CHIA[ten]:
        raise ValueError(f"{ten} khác bản đã khóa (SHA-256 không khớp)")
    return pd.read_csv(io.BytesIO(noi_dung))


def doc_phan(phan="train", cho_phep_test=False):
    """Trả về (X, y) của một phần; chỉ số của cả hai là dong_csv, theo thứ tự trong file chia."""
    kiem_tra_quyen(phan, cho_phep_test)
    ten, tap = PHAN[phan]
    chia = doc_file_chia(ten)
    sach = doc_sach().loc[chia.loc[chia["tap"] == tap, "dong_csv"]]
    return tach_dac_trung(sach), gan_nhan(sach)


def doc_mo_ta(phan="train", cho_phep_test=False):
    """shares và timedelta của một phần, để mô tả và phân tích lỗi; không đưa vào X. Khóa như doc_phan."""
    kiem_tra_quyen(phan, cho_phep_test)
    ten, tap = PHAN[phan]
    chia = doc_file_chia(ten)
    return doc_sach().loc[chia.loc[chia["tap"] == tap, "dong_csv"], ["shares", "timedelta"]]


def doc_mo_ta_train():
    """shares và timedelta của các bài TRAIN, chỉ để mô tả dữ liệu (EDA); không đưa vào X."""
    return doc_mo_ta("train")


def doc_url(phan="train", cho_phep_test=False):
    """url của một phần, để lấy tháng và ngày đăng (report/31). Khóa như doc_phan."""
    kiem_tra_quyen(phan, cho_phep_test)
    ten, tap = PHAN[phan]
    chia = doc_file_chia(ten)
    return doc_sach().loc[chia.loc[chia["tap"] == tap, "dong_csv"], "url"]


def doc_url_train():
    """url của các bài TRAIN (report/25, report/28)."""
    return doc_url("train")


def doc_fold():
    """Danh sách 5 cặp (vị trí học, vị trí kiểm định), dùng với .iloc trên doc_phan("train")."""
    fold = doc_file_chia("fold.csv")["fold"].to_numpy()
    return [((fold != k).nonzero()[0], (fold == k).nonzero()[0]) for k in range(SO_FOLD)]


def them_tham_so_phan(parser):
    """Thêm --phan train|test|t1|t2 (mặc định train) cho mọi script đánh giá."""
    parser.add_argument("--phan", choices=list(PHAN), default="train",
                        help=f"phần dữ liệu để chấm; khác train thì cần tag {TAG_KHOA}")
    return parser


def main():
    """Sinh ba file chia và bảng thống kê. Khác mã băm đã khóa thì báo lỗi và không ghi gì."""
    argparse.ArgumentParser(description=main.__doc__).parse_args()
    sach = doc_sach()
    file_chia = tao_file_chia(sach)
    ma = {ten: hashlib.sha256(nd).hexdigest() for ten, nd in file_chia.items()}
    for ten in file_chia:
        print(f"{ma[ten]}  {ten}")
    if ma != SHA256_CHIA:
        raise SystemExit("DỪNG: khác SHA256_CHIA đã khóa, không ghi file nào.")
    THU_MUC_CHIA.mkdir(exist_ok=True)
    for ten, nd in file_chia.items():
        (THU_MUC_CHIA / ten).write_bytes(nd)
    THU_MUC_KET_QUA.mkdir(parents=True, exist_ok=True)
    tk = thong_ke_chia(sach)
    ghi_csv(tk, THU_MUC_KET_QUA / "thong_ke.csv")
    print(tk.to_string(index=False))


if __name__ == "__main__":
    main()
