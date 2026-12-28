"""Kiểm tra môi trường: phiên bản thư viện, dữ liệu gốc nguyên vẹn, thư mục dữ liệu chỉ đọc.

Chạy trong container: docker compose run --rm lab pytest tests/ -q
"""

import errno
import hashlib
import sys
import uuid
from importlib.metadata import version
from pathlib import Path

import pytest

GOC_REPO = Path(__file__).resolve().parents[1]
CSV_GOC = Path("/data/goc/OnlineNewsPopularity.csv")
SHA256_CSV = "b66d9088632308cc27fa35af847650d174a5a50503987c4e511de94a99d1c218"
THU_VIEN_CAN_CO = {
    "numpy", "pandas", "scipy", "scikit-learn", "mpmath", "matplotlib", "pytest",
}


def doc_requirements():
    """Trả về {tên thư viện: phiên bản}. Dòng nào không ghim bằng '==' thì báo lỗi."""
    ghim = {}
    for dong in (GOC_REPO / "requirements.txt").read_text(encoding="utf-8").splitlines():
        dong = dong.split("#")[0].strip()
        if dong:
            ten, dau, so = dong.partition("==")
            assert dau and so, f"Chưa ghim phiên bản: {dong}"
            ghim[ten.strip()] = so.strip()
    return ghim


def test_python_312():
    assert sys.version_info[:2] == (3, 12)


def test_phien_ban_trung_requirements():
    """Image cũ (quên build lại sau khi sửa requirements.txt) sẽ bị phát hiện ở đây."""
    ghim = doc_requirements()
    assert set(ghim) == THU_VIEN_CAN_CO
    assert {ten: version(ten) for ten in ghim} == ghim


def test_sha256_csv_goc():
    """Đọc theo byte, không giải mã, để mã băm không phụ thuộc hệ điều hành."""
    with CSV_GOC.open("rb") as f:
        ma = hashlib.file_digest(f, "sha256").hexdigest()
    assert ma == SHA256_CSV


@pytest.mark.parametrize("thu_muc", ["/data/goc", "/data/tham_do"])
def test_thu_muc_du_lieu_chi_doc(thu_muc):
    """Ghi thử một file mới, tên ngẫu nhiên, nên không thể đè lên dữ liệu có sẵn.

    Đòi đúng lỗi EROFS (hệ thống tập tin chỉ đọc). Container chạy bằng root, nên lỗi
    này đến từ cờ :ro trong compose.yaml chứ không phải từ quyền của người dùng.
    """
    goc = Path(thu_muc)
    assert any(goc.iterdir()), f"{thu_muc} rỗng: thư mục trên máy gắn sai đường dẫn"
    tep = goc / f"thu_ghi_{uuid.uuid4().hex}.tam"
    try:
        with pytest.raises(OSError) as loi:
            tep.write_text("x")
        assert loi.value.errno == errno.EROFS
    finally:
        # Chỉ có tác dụng khi việc chặn bị hỏng: dọn file vừa ghi.
        if tep.exists():
            tep.unlink()
