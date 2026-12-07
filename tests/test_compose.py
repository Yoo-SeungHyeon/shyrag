from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

from shyrag import compose
from shyrag.errors import ComposeError


def test_normalize_services() -> None:
    assert compose.normalize_services("all") == ["tools", "embed", "rerank", "parse"]
    assert compose.normalize_services("models") == ["embed", "rerank", "parse"]
    assert compose.normalize_services("ocr, doc-tools") == ["tools", "parse"]
    assert compose.normalize_services(["vllm-rerank", "tools"]) == ["tools", "rerank"]
    with pytest.raises(ComposeError):
        compose.normalize_services("unknown")


def test_default_gpu_utils() -> None:
    assert compose.default_gpu_utils(48_000) == {"embed": 0.08, "rerank": 0.04, "parse": 0.10}
    assert compose.default_gpu_utils(24_576) == {"embed": 0.16, "rerank": 0.08, "parse": 0.20}
    assert compose.default_gpu_utils(16_384) == {"embed": 0.22, "rerank": 0.12, "parse": 0.34}


def test_sync_runtime_dir_and_env(tmp_path: Path) -> None:
    rdir = compose.sync_runtime_dir(tmp_path / "rt")
    assert (rdir / "compose.yaml").exists()
    assert (rdir / "doc-tools" / "Dockerfile").exists()
    assert (rdir / "doc-tools" / "server.py").exists()
    assert (rdir / "doc-tools" / "hwp_parser" / "hwp_parse.mjs").exists()

    mtime1 = (rdir / "compose.yaml").stat().st_mtime_ns
    compose.sync_runtime_dir(rdir)
    assert (rdir / "compose.yaml").stat().st_mtime_ns == mtime1

    models = tmp_path / "models #1 $DIR"
    for sub in ("kure-v3", "kure-reranker-nano"):
        d = models / sub
        d.mkdir(parents=True)
        (d / "config.json").write_text("{}", encoding="utf-8")
    _, env_partial = compose._write_env_file(
        rdir,
        gpu_id="0",
        gpu_utils={"embed": 0.08, "rerank": 0.04, "parse": 0.10},
        models_dir=models,
        fetch_models=["embed", "rerank"],
    )
    assert env_partial["RAG_SKIP_FETCH"] == "0"

    for sub in ("kure-v3", "kure-reranker-nano"):
        d = models / sub
        (d / "tokenizer.json").write_text("{}", encoding="utf-8")
        (d / "model.safetensors").write_bytes(b"weights")
    env_file, env_full = compose._write_env_file(
        rdir,
        gpu_id="0",
        gpu_utils={"embed": 0.08, "rerank": 0.04, "parse": 0.10},
        models_dir=models,
        fetch_models=["embed", "rerank"],
    )
    assert env_full["RAG_SKIP_FETCH"] == "1"
    txt = env_file.read_text(encoding="utf-8")
    assert "RAG_SKIP_FETCH='1'" in txt
    assert f"RAG_MODELS_MOUNT='{models.resolve().as_posix()}'" in txt


def test_up_reuses_existing_and_runs_sequential(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    commands: list[list[str]] = []
    healthy_urls = {"http://127.0.0.1:8002/health"}

    monkeypatch.setattr(compose, "check_docker", lambda: (True, "Docker 27 / Compose 2.30"))
    monkeypatch.setattr(compose, "detect_gpu", lambda gpu_id="0": ("RTX 6000", 49152))

    def fake_health(url: str, timeout: float = 3.0) -> tuple[bool, str]:
        return (url in healthy_urls, "ok" if url in healthy_urls else "down")

    def fake_run(cmd: list[str], *, capture: bool = False, extra_env=None) -> subprocess.CompletedProcess:
        commands.append(cmd)
        if "doc-tools" in cmd:
            healthy_urls.add("http://127.0.0.1:8005/health")
        if "vllm-rerank" in cmd:
            healthy_urls.add("http://127.0.0.1:8003/health")
        if "vllm-parse" in cmd:
            healthy_urls.add("http://127.0.0.1:8004/health")
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    monkeypatch.setattr(compose, "check_http_health", fake_health)
    monkeypatch.setattr(compose, "_run_compose", fake_run)

    statuses = compose.up("all", runtime_dir=tmp_path / "rt", wait=True)
    assert all(s.healthy for s in statuses)

    run_targets = [c[-1] for c in commands if c[-1] != "json"]
    assert run_targets == ["doc-tools", "model-fetch", "vllm-rerank", "vllm-parse"]


def test_up_gpu_missing_and_invalid_gpu_id_raises(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setattr(compose, "check_docker", lambda: (True, "Docker ok"))
    monkeypatch.setattr(compose, "list_gpus", lambda: {})
    monkeypatch.setattr(compose, "check_http_health", lambda url, timeout=3.0: (False, "down"))
    with pytest.raises(ComposeError, match="NVIDIA GPU"):
        compose.up("models", runtime_dir=tmp_path / "rt")

    monkeypatch.setattr(compose, "list_gpus", lambda: {"0": ("RTX 6000", 49152)})
    with pytest.raises(ComposeError, match="GPU 인덱스"):
        compose.up("embed", gpu_id="1", runtime_dir=tmp_path / "rt")
