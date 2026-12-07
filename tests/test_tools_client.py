from __future__ import annotations

import io
import json
import threading
import zipfile
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import pytest

from shyrag import _tools_client
from shyrag.config import RagConfig
from shyrag.errors import ToolsError


def _start_mock_tools(handler_cls):
    srv = ThreadingHTTPServer(("127.0.0.1", 0), handler_cls)
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    return srv, f"http://127.0.0.1:{srv.server_port}"


def test_tools_client_endpoints(tmp_path: Path) -> None:
    seen_queries: list[dict] = []

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_POST(self):
            length = int(self.headers["Content-Length"])
            _ = self.rfile.read(length)
            parsed = urlparse(self.path)
            qs = parse_qs(parsed.query)
            if parsed.path == "/hwp/render":
                seen_queries.append(qs)
                buf = io.BytesIO()
                with zipfile.ZipFile(buf, "w") as zf:
                    zf.writestr("meta.json", json.dumps({"pages": 2}))
                    zf.writestr("layout/0001.json", json.dumps({"bbox": {"w": 100, "h": 200}, "type": "Page", "children": []}))
                    zf.writestr("layout/0002.json", json.dumps({"bbox": {"w": 100, "h": 200}, "type": "Page", "children": []}))
                    if qs.get("layout_only", ["false"])[0] != "true":
                        zf.writestr("0001.png", b"png1")
                        zf.writestr("0002.png", b"png2")
                body = buf.getvalue()
                self.send_response(200)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            elif parsed.path == "/hwp/kordoc":
                body = "# 제목\n본문".encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            elif parsed.path == "/word/to-pdf":
                body = b"%PDF-1.4\n"
                self.send_response(200)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            elif parsed.path == "/word/to-docx":
                body = b"PK\x03\x04docx"
                self.send_response(200)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

    srv, url = _start_mock_tools(Handler)
    try:
        cfg = RagConfig(tools_url=url)
        src = tmp_path / "한글 문서.hwp"
        src.write_bytes(b"\xd0\xcf\x11\xe0dummy")

        out = tmp_path / "rendered"
        pages = _tools_client.hwp_render(src, out, layout_only=False, config=cfg)
        assert pages == 2
        assert (out / "0001.png").exists()
        assert (out / "layout" / "0002.json").exists()

        out_lo = tmp_path / "layout_only"
        pages2 = _tools_client.hwp_render(src, out_lo, layout_only=True, config=cfg)
        assert pages2 == 2
        assert not (out_lo / "0001.png").exists()
        assert (out_lo / "layout" / "0001.json").exists()
        assert seen_queries[-1]["layout_only"] == ["true"]

        assert _tools_client.hwp_kordoc(src, config=cfg) == "# 제목\n본문"

        pdf_out = _tools_client.word_to_pdf(src, tmp_path / "conv.pdf", config=cfg)
        assert pdf_out.read_bytes().startswith(b"%PDF")
        assert _tools_client.word_to_docx(src, config=cfg).startswith(b"PK")
    finally:
        srv.shutdown()


def test_tools_client_rejects_path_traversal_zip(tmp_path: Path) -> None:
    class EvilHandler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_POST(self):
            _ = self.rfile.read(int(self.headers["Content-Length"]))
            buf = io.BytesIO()
            with zipfile.ZipFile(buf, "w") as zf:
                zf.writestr("../escape.txt", b"evil")
            body = buf.getvalue()
            self.send_response(200)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    srv, url = _start_mock_tools(EvilHandler)
    try:
        src = tmp_path / "a.hwp"
        src.write_bytes(b"dummy")
        with pytest.raises(ToolsError, match="허용되지 않은 경로"):
            _tools_client.hwp_render(src, tmp_path / "out", config=RagConfig(tools_url=url))
    finally:
        srv.shutdown()


def test_tools_client_connection_error_hint(tmp_path: Path) -> None:
    src = tmp_path / "a.hwp"
    src.write_bytes(b"dummy")
    with pytest.raises(ToolsError, match="shyrag.compose.up"):
        _tools_client.hwp_kordoc(src, config=RagConfig(tools_url="http://127.0.0.1:1", tools_timeout=2))


def test_tools_client_truncated_pdf_preserves_existing(tmp_path: Path) -> None:
    class TruncatedHandler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_POST(self):
            _ = self.rfile.read(int(self.headers["Content-Length"]))
            self.send_response(200)
            self.send_header("Content-Length", "1000")
            self.end_headers()
            self.wfile.write(b"%PDF-1.4 partial")
            self.wfile.flush()
            self.close_connection = True

    srv, url = _start_mock_tools(TruncatedHandler)
    try:
        src = tmp_path / "a.docx"
        src.write_bytes(b"PKdummy")
        dest = tmp_path / "converted.pdf"
        dest.write_bytes(b"%PDF-ORIGINAL-GOOD")
        with pytest.raises(ToolsError, match="끊겼습니다|연결"):
            _tools_client.word_to_pdf(src, dest, config=RagConfig(tools_url=url))
        assert dest.read_bytes() == b"%PDF-ORIGINAL-GOOD"
    finally:
        srv.shutdown()


def test_hwp_render_reused_dir_cleans_stale_pages(tmp_path: Path) -> None:
    page_counts = [3, 1]

    class ShrinkHandler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_POST(self):
            _ = self.rfile.read(int(self.headers["Content-Length"]))
            n = page_counts.pop(0)
            buf = io.BytesIO()
            with zipfile.ZipFile(buf, "w") as zf:
                zf.writestr("meta.json", json.dumps({"pages": n}))
                for i in range(1, n + 1):
                    zf.writestr(f"layout/{i:04d}.json", json.dumps({"bbox": {"w": 100, "h": 200}, "type": "Page", "children": []}))
                    zf.writestr(f"{i:04d}.png", b"png")
            body = buf.getvalue()
            self.send_response(200)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    srv, url = _start_mock_tools(ShrinkHandler)
    try:
        cfg = RagConfig(tools_url=url)
        src = tmp_path / "doc.hwp"
        src.write_bytes(b"\xd0\xcf\x11\xe0dummy")
        out = tmp_path / "out"
        assert _tools_client.hwp_render(src, out, config=cfg) == 3
        (out / "caller.txt").write_text("keep", encoding="utf-8")

        assert _tools_client.hwp_render(src, out, config=cfg) == 1
        assert sorted(p.name for p in out.glob("*.png")) == ["0001.png"]
        assert sorted(p.name for p in (out / "layout").glob("*.json")) == ["0001.json"]
        assert (out / "caller.txt").exists()
    finally:
        srv.shutdown()
