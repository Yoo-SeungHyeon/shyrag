from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

import shyrag
from shyrag.embedding import DIM, MODEL
from shyrag.errors import EmbedError


def _start_embed_server(handler_cls):
    srv = ThreadingHTTPServer(("127.0.0.1", 0), handler_cls)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv, f"http://127.0.0.1:{srv.server_port}"


def test_embedding_batches_cache_and_query() -> None:
    calls: list[tuple[str, dict]] = []

    class MockEmbed(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_POST(self):
            payload = json.loads(self.rfile.read(int(self.headers["Content-Length"])).decode("utf-8"))
            calls.append((self.path, payload))
            if self.path == "/tokenize":
                body = json.dumps({"count": len(payload["prompt"])}).encode()
            elif self.path == "/v1/embeddings":
                inputs = payload["input"]
                data = [
                    {"index": i, "embedding": [float(i + 1)] + [0.0] * (DIM - 1)}
                    for i in reversed(range(len(inputs)))
                ]
                body = json.dumps({"data": data}).encode()
            else:
                self.send_response(404)
                self.end_headers()
                return
            self.send_response(200)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    srv, url = _start_embed_server(MockEmbed)
    try:
        chunks = shyrag.chunk("# 1장\n\n" + "가나다라 " * 50 + "\n\n## 1.1\n\n" + "마바사아 " * 50, target_chars=250, short_chars=50)
        assert len(chunks) >= 2

        cached_vec = [0.5] * DIM
        embedded = shyrag.embed(chunks, embed_url=url, cache={chunks[0].text_hash: cached_vec})
        assert len(embedded) == len(chunks)
        assert embedded[0].embedding == cached_vec
        assert embedded[0].tokens is None
        assert embedded[1].model == MODEL
        assert len(embedded[1].embedding) == DIM
        assert embedded[1].tokens is not None

        tokenize_calls = [p for path, p in calls if path == "/tokenize"]
        assert len(tokenize_calls) == len(chunks) - 1
        assert all(p["prompt"].startswith("passage: ") for p in tokenize_calls)

        qvec = shyrag.embed_query("문서 검색", embed_url=url)
        assert len(qvec) == DIM
        assert calls[-1][1]["input"] == ["query: 문서 검색"]

        hv = shyrag.to_halfvec([0.1234567, -1.5, 0.0])
        assert hv == "[0.123457,-1.5,0]"
    finally:
        srv.shutdown()


def test_embedding_rejects_over_limit_and_bad_dim() -> None:
    class BadServer(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_POST(self):
            payload = json.loads(self.rfile.read(int(self.headers["Content-Length"])).decode("utf-8"))
            if self.path == "/tokenize":
                cnt = 9000 if "HUGE" in payload["prompt"] else 10
                body = json.dumps({"count": cnt}).encode()
            else:
                body = json.dumps({"data": [{"index": 0, "embedding": [0.1, 0.2]}]}).encode()
            self.send_response(200)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    srv, url = _start_embed_server(BadServer)
    try:
        with pytest.raises(EmbedError, match="토큰 한도"):
            shyrag.embed_texts(["HUGE text"], embed_url=url)
        with pytest.raises(EmbedError, match="2048"):
            shyrag.embed_query("정상 질문", embed_url=url)
        with pytest.raises(EmbedError, match="빈 질문"):
            shyrag.embed_query("   ", embed_url=url)
    finally:
        srv.shutdown()
