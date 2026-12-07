from __future__ import annotations

import http.client
import json
import os
import re
import socket
import tempfile
import zipfile
from pathlib import Path
from urllib.parse import quote, urlencode, urlparse

from shyrag.config import RagConfig, resolve_config
from shyrag.errors import ToolsError

CHUNK_SIZE = 1024 * 1024
SAFE_RENDER_MEMBER = re.compile(r"^(?:meta\.json|\d{4,}\.png|layout/\d{4,}\.json)$")


def _connect(base_url: str, timeout: int) -> tuple[http.client.HTTPConnection, str]:
    parsed = urlparse(base_url.rstrip("/"))
    if parsed.scheme not in ("http", "https") or not parsed.hostname:
        raise ToolsError(f"올바른 tools_url이 아닙니다: {base_url!r}")
    port = parsed.port or (443 if parsed.scheme == "https" else 80)
    cls = http.client.HTTPSConnection if parsed.scheme == "https" else http.client.HTTPConnection
    return cls(parsed.hostname, port, timeout=timeout), parsed.path.rstrip("/")


def _read_exact_to_file(resp: http.client.HTTPResponse, dest: Path, expected: int | None) -> int:
    received = 0
    with dest.open("wb") as out:
        while chunk := resp.read(CHUNK_SIZE):
            out.write(chunk)
            received += len(chunk)
    if expected is not None and received != expected:
        raise ToolsError(f"doc-tools 응답이 중간에 끊겼습니다 (수신 {received:,} / 기대 {expected:,} 바이트)")
    return received


def _read_exact_bytes(resp: http.client.HTTPResponse, expected: int | None) -> bytes:
    buf = bytearray()
    while chunk := resp.read(CHUNK_SIZE):
        buf.extend(chunk)
    if expected is not None and len(buf) != expected:
        raise ToolsError(f"doc-tools 응답이 중간에 끊겼습니다 (수신 {len(buf):,} / 기대 {expected:,} 바이트)")
    return bytes(buf)


def _post_file(
    src: Path,
    endpoint: str,
    *,
    config: RagConfig | None = None,
    query: dict[str, str | int] | None = None,
    dest_file: Path | None = None,
) -> bytes:
    cfg = resolve_config(config)
    src = Path(src)
    if not src.exists():
        raise FileNotFoundError(f"파일이 없습니다: {src}")
    size = src.stat().st_size
    conn, prefix = _connect(cfg.tools_url, cfg.tools_timeout)
    path = f"{prefix}{endpoint}"
    if query:
        path += "?" + urlencode(query)

    headers = {
        "Content-Type": "application/octet-stream",
        "Content-Length": str(size),
        "X-Filename": quote(src.name),
    }
    connected = False
    tmp_path: Path | None = None
    try:
        conn.connect()
        connected = True
        conn.putrequest("POST", path)
        for k, v in headers.items():
            conn.putheader(k, v)
        conn.endheaders()
        with src.open("rb") as f:
            while chunk := f.read(CHUNK_SIZE):
                conn.send(chunk)

        resp = conn.getresponse()
        if resp.status != 200:
            try:
                raw_err = resp.read(4096).decode("utf-8", "replace")
            except Exception:
                raw_err = ""
            try:
                msg = json.loads(raw_err).get("error") or raw_err
            except Exception:
                msg = raw_err or resp.reason
            raise ToolsError(f"doc-tools({endpoint}) 오류({resp.status}): {msg.strip()}")

        cl_header = resp.getheader("Content-Length")
        expected = int(cl_header) if cl_header is not None and cl_header.isdigit() else None

        if dest_file is not None:
            dest_file = Path(dest_file)
            dest_file.parent.mkdir(parents=True, exist_ok=True)
            with tempfile.NamedTemporaryFile(prefix=".rag-dl-", suffix=".part", dir=dest_file.parent, delete=False) as tf:
                tmp_path = Path(tf.name)
            _read_exact_to_file(resp, tmp_path, expected)
            os.replace(tmp_path, dest_file)
            tmp_path = None
            return b""
        return _read_exact_bytes(resp, expected)
    except ToolsError:
        raise
    except (OSError, http.client.HTTPException, socket.timeout) as e:
        if not connected:
            raise ToolsError(
                f"doc-tools 서버({cfg.tools_url})에 연결할 수 없습니다: {e}. "
                "shyrag.compose.up('tools') 또는 'shyrag up --services tools'로 컨테이너를 먼저 실행하세요."
            ) from e
        raise ToolsError(f"doc-tools({endpoint}) 처리 중 연결이 끊기거나 시간 초과되었습니다: {e}") from e
    finally:
        conn.close()
        if tmp_path is not None:
            tmp_path.unlink(missing_ok=True)


def hwp_render(
    src: Path,
    out_dir: Path,
    *,
    width: int = 1664,
    layout_only: bool = False,
    config: RagConfig | None = None,
) -> int:
    cfg = resolve_config(config)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(prefix=".hwp-stage-", dir=out_dir) as stage_str:
        stage = Path(stage_str)
        zip_path = stage / "render.zip"
        _post_file(
            src,
            "/hwp/render",
            config=cfg,
            query={
                "width": width,
                "procs": max(1, cfg.rhwp_procs),
                "max_pages": cfg.max_pages,
                "layout_only": "true" if layout_only else "false",
            },
            dest_file=zip_path,
        )
        pages = 0
        max_unzip_bytes = max(cfg.unzip_max_mb, 2048) * 2**20
        with zipfile.ZipFile(zip_path, "r") as zf:
            infos = zf.infolist()
            total_uncompressed = sum(i.file_size for i in infos)
            if total_uncompressed > max_unzip_bytes:
                raise ToolsError(
                    f"doc-tools 응답 ZIP 해제 크기({total_uncompressed // 2**20:,}MB)가 상한을 넘습니다"
                )
            for info in infos:
                name = info.filename
                if not SAFE_RENDER_MEMBER.match(name):
                    raise ToolsError(f"doc-tools 응답 ZIP에 허용되지 않은 경로가 있습니다: {name!r}")
                if name == "meta.json":
                    meta = json.loads(zf.read(name).decode("utf-8"))
                    pages = int(meta["pages"])
                    continue
                target = stage / "extracted" / name
                target.parent.mkdir(parents=True, exist_ok=True)
                with zf.open(info, "r") as zsrc, target.open("wb") as dst:
                    while buf := zsrc.read(CHUNK_SIZE):
                        dst.write(buf)

        if pages <= 0:
            raise ToolsError("doc-tools 응답에 유효한 쪽 수(meta.json)가 없습니다")

        extracted = stage / "extracted"
        staged_layouts = sorted(
            (p for p in (extracted / "layout").glob("*.json") if p.stem.isdigit()),
            key=lambda p: int(p.stem),
        ) if (extracted / "layout").exists() else []
        if len(staged_layouts) != pages:
            raise ToolsError(f"doc-tools 응답 layout 개수가 맞지 않습니다: 기대 {pages}개, 실제 {len(staged_layouts)}개")

        staged_pngs = sorted(
            (p for p in extracted.glob("*.png") if p.stem.isdigit()),
            key=lambda p: int(p.stem),
        ) if not layout_only else []
        if not layout_only and len(staged_pngs) != pages:
            raise ToolsError(f"doc-tools 응답 PNG 개수가 맞지 않습니다: 기대 {pages}장, 실제 {len(staged_pngs)}장")

        if not layout_only:
            for old_png in out_dir.glob("*.png"):
                if old_png.stem.isdigit():
                    old_png.unlink(missing_ok=True)
            for src_png in staged_pngs:
                os.replace(src_png, out_dir / src_png.name)

        layout_dest = out_dir / "layout"
        layout_dest.mkdir(parents=True, exist_ok=True)
        for old_json in layout_dest.glob("*.json"):
            if old_json.stem.isdigit():
                old_json.unlink(missing_ok=True)
        for src_json in staged_layouts:
            os.replace(src_json, layout_dest / src_json.name)

        return pages


def hwp_kordoc(src: Path, *, config: RagConfig | None = None) -> str:
    raw = _post_file(src, "/hwp/kordoc", config=config)
    return raw.decode("utf-8", "replace")


def word_to_pdf(src: Path, dest_pdf: Path, *, config: RagConfig | None = None) -> Path:
    dest_pdf = Path(dest_pdf)
    _post_file(src, "/word/to-pdf", config=config, dest_file=dest_pdf)
    if not dest_pdf.exists() or dest_pdf.stat().st_size == 0:
        raise ToolsError("doc-tools에서 빈 PDF가 반환되었습니다")
    return dest_pdf


def word_to_docx(src: Path, *, config: RagConfig | None = None) -> bytes:
    data = _post_file(src, "/word/to-docx", config=config)
    if not data:
        raise ToolsError("doc-tools에서 빈 docx가 반환되었습니다")
    return data
