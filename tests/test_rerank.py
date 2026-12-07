from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

import shyrag
from shyrag.errors import RerankError


def test_rerank_sorts_and_falls_back_on_error() -> None:
    class MockRerank(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_POST(self):
            _ = self.rfile.read(int(self.headers["Content-Length"]))
            body = json.dumps(
                {
                    "results": [
                        {"index": 0, "relevance_score": 0.2},
                        {"index": 1, "relevance_score": 0.9},
                        {"index": 2, "relevance_score": 0.9},
                    ]
                }
            ).encode()
            self.send_response(200)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    srv = ThreadingHTTPServer(("127.0.0.1", 0), MockRerank)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        url = f"http://127.0.0.1:{srv.server_port}"
        items = [
            {"id": "a", "text": "상품 안내", "score": 0.8},
            {"id": "b", "text": "배송 정책 안내", "score": 0.7},
            {"id": "c", "text": "환불 절차 안내", "score": 0.6},
        ]
        ranked = shyrag.rerank("배송 정책", items, top_k=2, rerank_url=url)
        assert [r["id"] for r in ranked] == ["b", "c"]
        assert ranked[0]["score"] == 0.9
        assert "note" not in ranked[0]

        chunks = shyrag.chunk("# 제목\n\n배송 정책 안내")
        r_chunks = shyrag.rerank("배송", chunks, top_k=1, text_key="body", rerank_url=url)
        assert len(r_chunks) == 1
    finally:
        srv.shutdown()

    class Truncated503(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_POST(self):
            _ = self.rfile.read(int(self.headers["Content-Length"]))
            self.send_response(503)
            self.send_header("Content-Length", "500")
            self.end_headers()
            self.wfile.write(b"partial error")
            self.wfile.flush()
            self.close_connection = True

    srv503 = ThreadingHTTPServer(("127.0.0.1", 0), Truncated503)
    threading.Thread(target=srv503.serve_forever, daemon=True).start()
    try:
        fb503 = shyrag.rerank("배송 정책", items, top_k=2, rerank_url=f"http://127.0.0.1:{srv503.server_port}")
        assert [r["id"] for r in fb503] == ["a", "b"]
        assert "503" in fb503[0]["note"]
    finally:
        srv503.shutdown()

    fallback = shyrag.rerank("배송 정책", items, top_k=2, rerank_url="http://127.0.0.1:1")
    assert [r["id"] for r in fallback] == ["a", "b"]
    assert fallback[0]["score"] == 0.8
    assert "note" in fallback[0]

    with pytest.raises(RerankError):
        shyrag.score_pairs("배송 정책", ["문서1"], rerank_url="http://127.0.0.1:1")
