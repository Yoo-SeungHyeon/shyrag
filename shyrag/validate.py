from __future__ import annotations

import hashlib
import re
import tempfile
import zipfile
from pathlib import Path, PureWindowsPath
from typing import BinaryIO

from shyrag.config import RagConfig, resolve_config
from shyrag.errors import ValidationError
from shyrag.types import FileInfo

MAGIC: dict[str, tuple[bytes, ...]] = {
    "pdf": (b"%PDF",),
    "hwp": (b"\xd0\xcf\x11\xe0",),
    "hwpx": (b"PK",),
    "xls": (b"\xd0\xcf\x11\xe0",),
    "xlsx": (b"PK",),
    "doc": (b"{\\rtf", b"\xd0\xcf\x11\xe0"),
    "docx": (b"PK",),
    "rtf": (b"{\\rtf",),
}

HWPML = re.compile(rb"(?:\s|<\?xml.*?\?>|<!--.*?-->)*+<(?:!DOCTYPE\s+)?HWPML[\s>/\[]", re.DOTALL)

ZIP_MAIN: dict[str, str] = {
    "docx": "word/document.xml",
    "xlsx": "xl/workbook.xml",
    "hwpx": "Contents/section0.xml",
}

SUPPORTED_EXTENSIONS = frozenset(MAGIC.keys())


def check_ext(name: str) -> str:
    ext = Path(name).suffix.lower().lstrip(".")
    if ext not in MAGIC:
        raise ValidationError(f"지원하지 않는 형식입니다: .{ext} (가능: {', '.join(MAGIC)})")
    return ext


def _check_content(ext: str, head: bytes) -> None:
    if b"DRMONE" in head[:32]:
        raise ValidationError("DRM 이 걸린 파일입니다. DRM 을 해제한 뒤 사용하세요")
    ok = head.startswith(MAGIC[ext]) or (ext == "hwp" and bool(HWPML.match(head.removeprefix(b"\xef\xbb\xbf"))))
    if not ok:
        raise ValidationError(f"파일 내용이 .{ext} 형식이 아닙니다 (확장자와 실제 형식이 다름)")


def _check_zip(ext: str, path: Path, unzip_max_mb: int) -> None:
    if ext not in ZIP_MAIN:
        return
    try:
        with zipfile.ZipFile(path) as z:
            names = z.namelist()
            size = sum(i.file_size for i in z.infolist())
    except (zipfile.BadZipFile, NotImplementedError):
        raise ValidationError(f"파일 내용이 .{ext} 형식이 아닙니다 (ZIP 을 열 수 없음)") from None
    if ZIP_MAIN[ext] not in names:
        raise ValidationError(f"파일 내용이 .{ext} 형식이 아닙니다 ({ZIP_MAIN[ext]} 없음)")
    if size > unzip_max_mb * 2**20:
        raise ValidationError(f"압축을 풀면 상한 {unzip_max_mb:,}MB 를 넘습니다 (압축 폭탄일 수 있음)")


def _scan_path(path: Path, upload_max_mb: int) -> tuple[bytes, int, str]:
    h = hashlib.sha256()
    head = b""
    size = 0
    limit = upload_max_mb * 2**20
    with path.open("rb") as f:
        while block := f.read(1024 * 1024):
            size += len(block)
            if size > limit:
                raise ValidationError(f"파일이 상한 {upload_max_mb:,}MB 를 넘습니다")
            if len(head) < 1024:
                head += block[: 1024 - len(head)]
            h.update(block)
    return head, size, h.hexdigest()


def _scan_stream(stream: BinaryIO, tmp: Path, upload_max_mb: int) -> tuple[bytes, int, str]:
    h = hashlib.sha256()
    head = b""
    size = 0
    limit = upload_max_mb * 2**20
    with tmp.open("wb") as f:
        while block := stream.read(1024 * 1024):
            size += len(block)
            if size > limit:
                raise ValidationError(f"파일이 상한 {upload_max_mb:,}MB 를 넘습니다")
            if len(head) < 1024:
                head += block[: 1024 - len(head)]
            h.update(block)
            f.write(block)
    return head, size, h.hexdigest()


def validate_file(
    src: str | Path | BinaryIO,
    *,
    filename: str | None = None,
    config: RagConfig | None = None,
) -> FileInfo:
    cfg = resolve_config(config)

    if isinstance(src, (str, Path)):
        path = Path(src)
        if not path.is_file():
            raise FileNotFoundError(f"파일이 없습니다: {path}")
        raw_name = filename if filename is not None else path.name
        name = PureWindowsPath(raw_name).name
        if not name:
            raise ValidationError("파일 이름이 없습니다")
        ext = check_ext(name)
        head, size, sha256 = _scan_path(path, cfg.upload_max_mb)
        _check_content(ext, head)
        _check_zip(ext, path, cfg.unzip_max_mb)
        return FileInfo(filename=name, ext=ext, size=size, sha256=sha256, doc_no=sha256[:16])

    if not filename:
        raise ValidationError("스트림 입력 시 filename 인자가 필요합니다")
    name = PureWindowsPath(filename).name
    if not name:
        raise ValidationError("파일 이름이 없습니다")
    ext = check_ext(name)

    with tempfile.TemporaryDirectory(prefix="rag-val-") as td:
        tmp = Path(td) / "input.part"
        head, size, sha256 = _scan_stream(src, tmp, cfg.upload_max_mb)
        _check_content(ext, head)
        _check_zip(ext, tmp, cfg.unzip_max_mb)
    return FileInfo(filename=name, ext=ext, size=size, sha256=sha256, doc_no=sha256[:16])
