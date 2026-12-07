from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from shyrag import pdf
from shyrag.config import RagConfig


def _make_simple_pdf(path: Path, pages_lines: list[list[str]]) -> Path:
    objs: list[bytes] = []

    def add(data: bytes) -> int:
        objs.append(data)
        return len(objs)

    font_id = add(b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>")
    pages_id = add(b"")
    page_ids: list[int] = []

    for lines in pages_lines:
        stream_parts = [b"BT /F1 12 Tf"]
        y = 780
        for ln in lines:
            esc = ln.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
            stream_parts.append(f"1 0 0 1 72 {y} Tm ({esc}) Tj".encode("latin-1"))
            y -= 30
        stream_parts.append(b"ET")
        stream = b"\n".join(stream_parts)
        content_id = add(f"<< /Length {len(stream)} >>\nstream\n".encode() + stream + b"\nendstream")
        pid = add(
            f"<< /Type /Page /Parent {pages_id} 0 R /MediaBox [0 0 595 842] "
            f"/Resources << /Font << /F1 {font_id} 0 R >> >> /Contents {content_id} 0 R >>".encode()
        )
        page_ids.append(pid)

    kids = " ".join(f"{pid} 0 R" for pid in page_ids)
    objs[pages_id - 1] = f"<< /Type /Pages /Kids [{kids}] /Count {len(page_ids)} >>".encode()
    catalog_id = add(f"<< /Type /Catalog /Pages {pages_id} 0 R >>".encode())

    out = bytearray(b"%PDF-1.4\n")
    offsets = [0]
    for i, obj in enumerate(objs, start=1):
        offsets.append(len(out))
        out += f"{i} 0 obj\n".encode() + obj + b"\nendobj\n"
    xref_pos = len(out)
    out += f"xref\n0 {len(objs) + 1}\n0000000000 65535 f \n".encode()
    for off in offsets[1:]:
        out += f"{off:010d} 00000 n \n".encode()
    out += f"trailer\n<< /Size {len(objs) + 1} /Root {catalog_id} 0 R >>\nstartxref\n{xref_pos}\n%%EOF\n".encode()
    path.write_bytes(bytes(out))
    return path


def test_pdf_render_and_text_mode(tmp_path: Path) -> None:
    p = _make_simple_pdf(
        tmp_path / "doc.pdf",
        [
            ["1. Overview", "Hello PDFium world.", "2026-01-01"],
            [],
        ],
    )
    r = pdf.render(p, tmp_path / "imgs")
    assert r.format == "pdf"
    assert r.pages == 2
    assert len(r.image_paths) == 2
    assert r.blank_pages == [2]
    assert r.warnings

    doc = pdf.parse(p, mode="text")
    assert doc.format == "pdf"
    assert len(doc.pages) == 2
    assert "## 1. Overview" in doc.pages[0].markdown
    assert "Hello PDFium world." in doc.pages[0].markdown
    assert doc.pages[0].boxes
    assert all(0.0 <= b.x0 <= b.x1 <= 1.0 and 0.0 <= b.y0 <= b.y1 <= 1.0 for b in doc.pages[0].boxes)


def test_pdf_ocr_and_hybrid_modes(tmp_path: Path) -> None:
    p = _make_simple_pdf(tmp_path / "ocr.pdf", [["1. Overview", "Body text from layer."]])
    r = pdf.render(p, tmp_path / "imgs")

    nemotron_reply = (
        "<x_0.1><y_0.05>1. Overview<x_0.5><y_0.12><class_Title>"
        "<x_0.1><y_0.15>OCR body<x_0.8><y_0.25><class_Text>"
        "<x_0.1><y_0.30><table><tr><th>ColA</th><th>ColB</th></tr><tr><td>1</td><td>2</td></tr></table><x_0.8><y_0.50><class_Table>"
    )

    class MockOCR(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_POST(self):
            _ = self.rfile.read(int(self.headers["Content-Length"]))
            body = json.dumps({"choices": [{"message": {"content": nemotron_reply}, "finish_reason": "stop"}]}).encode()
            self.send_response(200)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    srv = ThreadingHTTPServer(("127.0.0.1", 0), MockOCR)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        cfg = RagConfig(ocr_url=f"http://127.0.0.1:{srv.server_port}/v1")

        ocr_doc = pdf.parse(p, mode="ocr", images_dir=r.out_dir, config=cfg)
        assert "| ColA | ColB |" in ocr_doc.markdown
        assert "OCR body" in ocr_doc.markdown

        hyb_doc = pdf.parse(p, mode="hybrid", images_dir=r.out_dir, config=cfg)
        assert "| ColA | ColB |" in hyb_doc.markdown
        assert "1. Overview" in hyb_doc.markdown
    finally:
        srv.shutdown()


def test_pdf_max_pages_enforced_in_parse_and_stale_png_cleanup(tmp_path: Path) -> None:
    import pytest
    from shyrag.errors import ParseError

    p2 = _make_simple_pdf(tmp_path / "two.pdf", [["Page 1"], ["Page 2"]])
    p1 = _make_simple_pdf(tmp_path / "one.pdf", [["Only Page 1"]])

    out = tmp_path / "out"
    r2 = pdf.render(p2, out)
    assert len(r2.image_paths) == 2
    (out / "keep.txt").write_text("caller file", encoding="utf-8")

    r1 = pdf.render(p1, out)
    assert r1.pages == 1
    assert not (out / "0002.png").exists()
    assert (out / "keep.txt").exists()

    strict = RagConfig(max_pages=1)
    with pytest.raises(ParseError, match="상한"):
        pdf.parse(p2, mode="text", config=strict)
    with pytest.raises(ParseError, match="상한"):
        pdf.parse(p2, mode="ocr", images_dir=out, config=strict)
