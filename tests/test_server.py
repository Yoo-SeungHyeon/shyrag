from __future__ import annotations

import importlib.util
import sys
import threading
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path

import pytest

SERVER_PATH = Path(__file__).resolve().parent.parent / "shyrag" / "docker" / "doc-tools" / "server.py"
spec = importlib.util.spec_from_file_location("doc_tools_server", SERVER_PATH)
assert spec and spec.loader
server_mod = importlib.util.module_from_spec(spec)
sys.modules["doc_tools_server"] = server_mod
spec.loader.exec_module(server_mod)


def test_safe_filename_and_clamp() -> None:
    assert server_mod._safe_filename("../../etc/passwd", "a.hwp") == "passwd"
    assert server_mod._safe_filename(r"C:\evil\dir\문서.hwp", "a.hwp") == "문서.hwp"
    assert server_mod._safe_filename("..", "fallback.hwp") == "fallback.hwp"
    assert len(server_mod._safe_filename("a" * 300 + ".hwp", "a.hwp")) <= 200

    assert server_mod._clamp_int("1664", lo=256, hi=4096, name="width") == 1664
    with pytest.raises(ValueError, match="범위"):
        server_mod._clamp_int("0", lo=256, hi=4096, name="width")
    with pytest.raises(ValueError, match="범위"):
        server_mod._clamp_int("999", lo=1, hi=16, name="procs")


def test_health_cached_and_bad_params_rejected(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = 0

    def fake_ver(cmd: list[str]) -> str:
        nonlocal calls
        calls += 1
        return f"mock-{cmd[0]}"

    monkeypatch.setattr(server_mod, "_CACHED_HEALTH", None)
    monkeypatch.setattr(server_mod, "_tool_version", fake_ver)

    srv = ThreadingHTTPServer(("127.0.0.1", 0), server_mod.DocToolsHandler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{srv.server_port}"
    try:
        for _ in range(3):
            with urllib.request.urlopen(f"{base}/health", timeout=3) as r:
                assert r.status == 200
        assert calls == 3

        req = urllib.request.Request(
            f"{base}/hwp/render?width=-10",
            data=b"dummy",
            headers={"Content-Length": "5"},
            method="POST",
        )
        with pytest.raises(urllib.error.HTTPError) as exc:
            urllib.request.urlopen(req, timeout=3)
        assert exc.value.code == 400
    finally:
        srv.shutdown()
