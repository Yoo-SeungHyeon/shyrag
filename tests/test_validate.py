from __future__ import annotations

import io
import zipfile
from pathlib import Path

import pytest

import shyrag
from shyrag.config import RagConfig
from shyrag.errors import ValidationError


def _make_zip(path: Path, members: dict[str, bytes]) -> Path:
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for name, data in members.items():
            zf.writestr(name, data)
    return path


def test_validate_pdf_and_stream(tmp_path: Path) -> None:
    p = tmp_path / "sample.pdf"
    p.write_bytes(b"%PDF-1.7\n1 0 obj\n<<>>\nendobj\n")
    info = shyrag.validate(p)
    assert info.ext == "pdf"
    assert info.filename == "sample.pdf"
    assert info.size == p.stat().st_size
    assert len(info.sha256) == 64
    assert info.doc_no == info.sha256[:16]

    stream_info = shyrag.validate(io.BytesIO(p.read_bytes()), filename=r"C:\evil\..\dir/sample.pdf")
    assert stream_info.filename == "sample.pdf"
    assert stream_info.sha256 == info.sha256


def test_validate_hwp_ole2_and_hwpml(tmp_path: Path) -> None:
    ole = tmp_path / "a.hwp"
    ole.write_bytes(b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1" + b"\x00" * 64)
    assert shyrag.validate(ole).ext == "hwp"

    hwpml = tmp_path / "b.hwp"
    hwpml.write_bytes(b"\xef\xbb\xbf<?xml version='1.0'?><!-- c --><HWPML Version='2.8'></HWPML>")
    assert shyrag.validate(hwpml).ext == "hwp"

    fake_hwpml = tmp_path / "bad.hwp"
    fake_hwpml.write_bytes(b"<HWPML-extra></HWPML-extra>")
    with pytest.raises(ValidationError):
        shyrag.validate(fake_hwpml)


def test_validate_drm_rejected(tmp_path: Path) -> None:
    p = tmp_path / "secret.pdf"
    p.write_bytes(b"\x00\x01DRMONE\x00\x02rest")
    with pytest.raises(ValidationError, match="DRM"):
        shyrag.validate(p)


def test_validate_zip_main_and_bomb(tmp_path: Path) -> None:
    good_docx = _make_zip(tmp_path / "ok.docx", {"word/document.xml": b"<w:document/>"})
    assert shyrag.validate(good_docx).ext == "docx"

    wrong_docx = _make_zip(tmp_path / "wrong.docx", {"xl/workbook.xml": b"<workbook/>"})
    with pytest.raises(ValidationError, match="word/document.xml"):
        shyrag.validate(wrong_docx)

    bomb = _make_zip(tmp_path / "bomb.xlsx", {"xl/workbook.xml": b"0" * (2 * 1024 * 1024)})
    with pytest.raises(ValidationError, match="압축"):
        shyrag.validate(bomb, config=RagConfig(unzip_max_mb=1))


def test_validate_size_limit_and_bad_ext(tmp_path: Path) -> None:
    big = tmp_path / "big.pdf"
    big.write_bytes(b"%PDF-" + b"a" * (2 * 1024 * 1024))
    with pytest.raises(ValidationError, match="상한"):
        shyrag.validate(big, config=RagConfig(upload_max_mb=1))

    txt = tmp_path / "note.txt"
    txt.write_text("hello", encoding="utf-8")
    with pytest.raises(ValidationError, match="지원하지 않는 형식"):
        shyrag.validate(txt)
