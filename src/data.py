"""Đọc, làm sạch và gán nhãn tập Online News Popularity.

Trình tự: doc_goc -> lam_sach -> gan_nhan / tach_dac_trung.
Module này xử lý TOÀN BỘ dữ liệu, chưa biết train hay test. Mã huấn luyện và đánh giá
phải lấy dữ liệu qua split.doc_phan, nơi có khóa tập test; không gọi doc_sach trực tiếp.

Chạy: docker compose run --rm lab python src/data.py
Sinh: các bảng trong results/du_lieu/ (xem bang_ket_qua)
"""

import hashlib
import io
from pathlib import Path

import pandas as pd

GOC_REPO = Path(__file__).resolve().parents[1]
CSV_GOC = Path("/data/goc/OnlineNewsPopularity.csv")
SHA256_CSV = "b66d9088632308cc27fa35af847650d174a5a50503987c4e511de94a99d1c218"
THU_MUC_KET_QUA = GOC_REPO / "results" / "du_lieu"

NGUONG_PHO_BIEN = 1400
COT_TY_LE = ["n_unique_tokens", "n_non_stop_words", "n_non_stop_unique_tokens"]
COT_NGOAI_X = ["url", "timedelta", "shares"]
COT_KW_CO_AM = ["kw_min_min", "kw_avg_min", "kw_min_avg"]

# Từ điển dữ liệu, đúng thứ tự cột trong CSV: tên -> (nhóm, mô tả).
# Mô tả viết lại bằng tiếng Việt từ file .names; nhóm theo mục 3.1 của đề cương.
_ND = "Tiêu đề, nội dung, từ khóa"
_LK = "Liên kết và đa phương tiện"
_CD = "Chủ đề"
_KW = "Thống kê từ khóa"
_TC = "Thống kê bài tham chiếu"
_NG = "Ngày đăng và cuối tuần"
_LDA = "LDA"
_CX = "Cảm xúc và tính chủ quan"
_KD = "Không dùng để dự đoán"
_MT = "Mục tiêu"
TU_DIEN = {
    "url": (_KD, "Địa chỉ của bài viết"),
    "timedelta": (_KD, "Số ngày từ lúc đăng bài đến lúc thu thập dữ liệu"),
    "n_tokens_title": (_ND, "Số từ trong tiêu đề"),
    "n_tokens_content": (_ND, "Số từ trong nội dung"),
    "n_unique_tokens": (_ND, "Tỷ lệ từ khác nhau trong nội dung"),
    "n_non_stop_words": (_ND, "Tỷ lệ từ không phải từ dừng trong nội dung"),
    "n_non_stop_unique_tokens": (_ND, "Tỷ lệ từ khác nhau trong số từ không phải từ dừng"),
    "num_hrefs": (_LK, "Số liên kết"),
    "num_self_hrefs": (_LK, "Số liên kết tới bài khác của Mashable"),
    "num_imgs": (_LK, "Số hình ảnh"),
    "num_videos": (_LK, "Số video"),
    "average_token_length": (_ND, "Độ dài trung bình của từ trong nội dung"),
    "num_keywords": (_ND, "Số từ khóa trong siêu dữ liệu"),
    "data_channel_is_lifestyle": (_CD, "Bài thuộc chủ đề Đời sống"),
    "data_channel_is_entertainment": (_CD, "Bài thuộc chủ đề Giải trí"),
    "data_channel_is_bus": (_CD, "Bài thuộc chủ đề Kinh doanh"),
    "data_channel_is_socmed": (_CD, "Bài thuộc chủ đề Mạng xã hội"),
    "data_channel_is_tech": (_CD, "Bài thuộc chủ đề Công nghệ"),
    "data_channel_is_world": (_CD, "Bài thuộc chủ đề Thế giới"),
    "kw_min_min": (_KW, "Từ khóa kém nhất: lượt chia sẻ nhỏ nhất"),
    "kw_max_min": (_KW, "Từ khóa kém nhất: lượt chia sẻ lớn nhất"),
    "kw_avg_min": (_KW, "Từ khóa kém nhất: lượt chia sẻ trung bình"),
    "kw_min_max": (_KW, "Từ khóa tốt nhất: lượt chia sẻ nhỏ nhất"),
    "kw_max_max": (_KW, "Từ khóa tốt nhất: lượt chia sẻ lớn nhất"),
    "kw_avg_max": (_KW, "Từ khóa tốt nhất: lượt chia sẻ trung bình"),
    "kw_min_avg": (_KW, "Từ khóa trung bình: lượt chia sẻ nhỏ nhất"),
    "kw_max_avg": (_KW, "Từ khóa trung bình: lượt chia sẻ lớn nhất"),
    "kw_avg_avg": (_KW, "Từ khóa trung bình: lượt chia sẻ trung bình"),
    "self_reference_min_shares": (_TC, "Lượt chia sẻ nhỏ nhất của các bài Mashable được dẫn"),
    "self_reference_max_shares": (_TC, "Lượt chia sẻ lớn nhất của các bài Mashable được dẫn"),
    "self_reference_avg_sharess": (_TC, "Lượt chia sẻ trung bình của các bài Mashable được dẫn"),
    "weekday_is_monday": (_NG, "Đăng vào Thứ Hai"),
    "weekday_is_tuesday": (_NG, "Đăng vào Thứ Ba"),
    "weekday_is_wednesday": (_NG, "Đăng vào Thứ Tư"),
    "weekday_is_thursday": (_NG, "Đăng vào Thứ Năm"),
    "weekday_is_friday": (_NG, "Đăng vào Thứ Sáu"),
    "weekday_is_saturday": (_NG, "Đăng vào Thứ Bảy"),
    "weekday_is_sunday": (_NG, "Đăng vào Chủ nhật"),
    "is_weekend": (_NG, "Đăng vào cuối tuần"),
    "LDA_00": (_LDA, "Mức gần với chủ đề LDA số 0"),
    "LDA_01": (_LDA, "Mức gần với chủ đề LDA số 1"),
    "LDA_02": (_LDA, "Mức gần với chủ đề LDA số 2"),
    "LDA_03": (_LDA, "Mức gần với chủ đề LDA số 3"),
    "LDA_04": (_LDA, "Mức gần với chủ đề LDA số 4"),
    "global_subjectivity": (_CX, "Tính chủ quan của nội dung"),
    "global_sentiment_polarity": (_CX, "Sắc thái cảm xúc của nội dung (âm: tiêu cực)"),
    "global_rate_positive_words": (_CX, "Tỷ lệ từ tích cực trong nội dung"),
    "global_rate_negative_words": (_CX, "Tỷ lệ từ tiêu cực trong nội dung"),
    "rate_positive_words": (_CX, "Tỷ lệ từ tích cực trong số từ không trung tính"),
    "rate_negative_words": (_CX, "Tỷ lệ từ tiêu cực trong số từ không trung tính"),
    "avg_positive_polarity": (_CX, "Sắc thái trung bình của các từ tích cực"),
    "min_positive_polarity": (_CX, "Sắc thái nhỏ nhất của các từ tích cực"),
    "max_positive_polarity": (_CX, "Sắc thái lớn nhất của các từ tích cực"),
    "avg_negative_polarity": (_CX, "Sắc thái trung bình của các từ tiêu cực"),
    "min_negative_polarity": (_CX, "Sắc thái nhỏ nhất của các từ tiêu cực"),
    "max_negative_polarity": (_CX, "Sắc thái lớn nhất của các từ tiêu cực"),
    "title_subjectivity": (_CX, "Tính chủ quan của tiêu đề"),
    "title_sentiment_polarity": (_CX, "Sắc thái cảm xúc của tiêu đề"),
    "abs_title_subjectivity": (_CX, "Mức chủ quan tuyệt đối của tiêu đề"),
    "abs_title_sentiment_polarity": (_CX, "Độ lớn tuyệt đối của sắc thái cảm xúc tiêu đề"),
    "shares": (_MT, "Số lượt chia sẻ, dùng để tạo nhãn"),
}


def doc_goc(duong_dan=CSV_GOC):
    """Đọc CSV gốc và bỏ khoảng trắng quanh tên cột. Chỉ số = số thứ tự dòng dữ liệu, từ 0.

    Dừng nếu SHA-256 khác bản dùng trong đề tài: mọi chỉ số dòng đã khóa chỉ đúng với bản đó.
    """
    noi_dung = Path(duong_dan).read_bytes()
    if hashlib.sha256(noi_dung).hexdigest() != SHA256_CSV:
        raise ValueError(f"{duong_dan} khác bản dữ liệu của đề tài (SHA-256 không khớp)")
    df = pd.read_csv(io.BytesIO(noi_dung))
    df.columns = df.columns.str.strip()
    return df


def lam_sach(df):
    """Bỏ bản ghi có biến tỷ lệ ngoài [0, 1]; giữ nguyên chỉ số dòng CSV của bản ghi còn lại.

    Đây là quy tắc miền giá trị cố định trước, không ước lượng gì từ dữ liệu, nên áp dụng
    trước khi chia không gây rò rỉ. Ô thiếu cũng không thỏa điều kiện nên bị loại.
    """
    hop_le = df[COT_TY_LE].ge(0).all(axis=1) & df[COT_TY_LE].le(1).all(axis=1)
    return df[hop_le].copy()


def gan_nhan(df):
    """y = 1 (Popular) khi shares >= 1.400, ngược lại 0."""
    return (df["shares"] >= NGUONG_PHO_BIEN).astype(int).rename("y")


def tach_dac_trung(df):
    """X gồm 58 đặc trưng gốc (bộ FS0): bỏ url, timedelta và shares."""
    return df.drop(columns=COT_NGOAI_X)


def doc_sach(duong_dan=CSV_GOC):
    """Toàn bộ 39.643 bản ghi đã làm sạch, đủ 61 cột. CHỨA CẢ TEST: xem docstring của module."""
    return lam_sach(doc_goc(duong_dan))


def thong_ke(goc):
    """Bảng (chi_tieu, gia_tri): các số đếm để đối chiếu mục 3.2 của đề cương."""
    sach = lam_sach(goc)
    y = gan_nhan(sach)
    dong = {
        "so_ban_ghi_goc": len(goc),
        "so_cot": goc.shape[1],
        "so_dac_trung": tach_dac_trung(goc).shape[1],
        "so_o_thieu": int(goc.isna().sum().sum()),
        "so_dong_trung": int(goc.duplicated().sum()),
        "so_url_trung": int(goc["url"].duplicated().sum()),
        "so_ban_ghi_bi_loai": len(goc) - len(sach),
        "chi_so_ban_ghi_bi_loai": " ".join(map(str, goc.index.difference(sach.index))),
        "so_ban_ghi_sach": len(sach),
        "popular": int((y == 1).sum()),
        "unpopular": int((y == 0).sum()),
        "so_bai_khong_noi_dung": int((sach["n_tokens_content"] == 0).sum()),
        "so_bai_khong_chu_de": int((sach.filter(regex="^data_channel_is_") == 0).all(axis=1).sum()),
    }
    for cot in COT_KW_CO_AM:
        dong[f"{cot}_so_gia_tri_am"] = int((goc[cot] < 0).sum())
        dong[f"{cot}_so_gia_tri_bang_-1"] = int((goc[cot] == -1).sum())
    return pd.DataFrame(list(dong.items()), columns=["chi_tieu", "gia_tri"])


def kieu_du_lieu(cot):
    """Kiểu theo giá trị thực có, vì CSV lưu cả số nguyên lẫn biến 0/1 dưới dạng 731.0, 1.0."""
    if not pd.api.types.is_numeric_dtype(cot):
        return "chuỗi"
    if cot.isin([0, 1]).all():
        return "nhị phân"
    return "số nguyên" if (cot % 1 == 0).all() else "số thực"


def tu_dien_du_lieu(goc):
    """Từ điển 61 cột: nhóm, kiểu, min/max trước và sau làm sạch, mô tả."""
    sach = lam_sach(goc)
    dong = []
    for stt, (cot, (nhom, mo_ta)) in enumerate(TU_DIEN.items()):
        so = pd.api.types.is_numeric_dtype(goc[cot])
        dong.append({
            "stt": stt, "cot": cot, "nhom": nhom, "kieu": kieu_du_lieu(goc[cot]),
            "nho_nhat": goc[cot].min() if so else None,
            "lon_nhat": goc[cot].max() if so else None,
            "nho_nhat_sau_lam_sach": sach[cot].min() if so else None,
            "lon_nhat_sau_lam_sach": sach[cot].max() if so else None,
            "mo_ta": mo_ta,
        })
    return pd.DataFrame(dong)


def thoi_diem_kw_max_max(df):
    """So kw_max_max theo ngày đăng với shares lớn nhất của các bài đăng TRƯỚC ngày đó.

    Mỗi dòng là một giá trị timedelta, từ cũ đến mới; ngày sớm nhất bị bỏ vì chưa có bài nào
    trước nó. Hai cột bằng nhau phù hợp với cách hiểu: biến lấy từ các bài đã đăng trước, theo
    số shares ghi trong CSV. Các ngày không độc lập với nhau vì max tích lũy ít khi đổi; xem
    muc_kw_max_max.
    """
    ngay = df.groupby("timedelta").agg(
        kw_max_max=("kw_max_max", "max"), shares=("shares", "max")
    ).sort_index(ascending=False)
    ngay["shares_lon_nhat_truoc_do"] = ngay["shares"].cummax().shift(1)
    return ngay.drop(columns="shares").iloc[1:].reset_index()


def muc_kw_max_max(df):
    """Các mức khác nhau của max theo ngày: ngày đăng bài có đúng số shares đó, ngày mức này
    bắt đầu xuất hiện, và số ngày cùng dựa vào mức này.

    Mức có nhiều bài cùng shares thì lấy bài đăng gần nhất trước ngày xuất hiện.
    """
    dong = []
    for muc, nhom in thoi_diem_kw_max_max(df).groupby("kw_max_max", sort=True):
        xuat_hien = nhom["timedelta"].max()
        dang = df.loc[(df["shares"] == muc) & (df["timedelta"] > xuat_hien), "timedelta"]
        dong.append({"muc": muc, "timedelta_bai_co_shares_bang_muc": dang.min(),
                     "timedelta_bat_dau_xuat_hien": xuat_hien, "so_ngay": len(nhom)})
    return pd.DataFrame(dong)


def doi_chieu_shares(df):
    """Đối chiếu từng giá trị dương của 12 biến kw_*, self_reference_* với cột shares.

    Đếm số giá trị: không vượt shares lớn nhất của các bài đăng trước; trùng shares của ít nhất
    một bài đăng trước; trùng shares của bài bất kỳ. Trùng giá trị nhỏ là bằng chứng yếu, vì
    nhiều bài có cùng số shares. Biến trung bình không nhất thiết trùng shares của bài nào.
    """
    max_truoc = df.groupby("timedelta")["shares"].max().sort_index(ascending=False).cummax().shift(1)
    dang_som_nhat = df.groupby("shares")["timedelta"].max()
    dong = []
    for cot in df.filter(regex="^(kw_|self_reference_)"):
        duong = df.loc[df[cot] > 0, [cot, "timedelta"]]
        gia_tri, ngay = duong[cot], duong["timedelta"]
        dong.append({
            "bien": cot, "so_gia_tri_duong": len(duong),
            "khong_vuot_max_truoc": int((gia_tri <= ngay.map(max_truoc)).sum()),
            "trung_shares_bai_truoc": int((gia_tri.map(dang_som_nhat) > ngay).sum()),
            "trung_shares_bat_ky": int(gia_tri.isin(df["shares"]).sum()),
        })
    return pd.DataFrame(dong)


def bang_ket_qua(goc):
    """{tên file trong results/du_lieu: bảng}: mọi số liệu dùng trong report/02_du_lieu.md."""
    return {
        "thong_ke.csv": thong_ke(goc),
        "tu_dien_du_lieu.csv": tu_dien_du_lieu(goc),
        "thoi_diem_kw_max_max.csv": thoi_diem_kw_max_max(goc),
        "muc_kw_max_max.csv": muc_kw_max_max(goc),
        "doi_chieu_shares.csv": doi_chieu_shares(goc),
    }


def ghi_csv(bang, duong_dan):
    """Ghi CSV UTF-8, xuống dòng LF cố định để chạy lại cho file trùng từng byte."""
    bang.to_csv(duong_dan, index=False, encoding="utf-8", lineterminator="\n")


def main():
    THU_MUC_KET_QUA.mkdir(parents=True, exist_ok=True)
    for ten, bang in bang_ket_qua(doc_goc()).items():
        ghi_csv(bang, THU_MUC_KET_QUA / ten)
        if len(bang) < 60:
            print(f"--- {ten}\n{bang.to_string(index=False)}")


if __name__ == "__main__":
    main()
