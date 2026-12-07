from __future__ import annotations

import json
import os
import shutil
import subprocess
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Iterable

from shyrag.config import EMBED_PORT, OCR_PORT, RERANK_PORT, TOOLS_PORT, RagConfig, resolve_config
from shyrag.errors import ComposeError
from shyrag.types import DoctorReport, ServiceStatus

PROJECT_NAME = "shyrag"
DEFAULT_RUNTIME_DIR = Path.home() / ".shyrag" / "runtime"

SERVICE_SPECS: dict[str, dict] = {
    "tools": {
        "compose_service": "doc-tools",
        "port": TOOLS_PORT,
        "health_path": "/health",
        "needs_gpu": False,
        "model_subdir": None,
        "revision": None,
    },
    "embed": {
        "compose_service": "vllm-embed",
        "port": EMBED_PORT,
        "health_path": "/health",
        "needs_gpu": True,
        "model_subdir": "kure-v3",
        "revision": "c74871cd57f3377c8b7c3ed9f4ac0fff22a898a3",
    },
    "rerank": {
        "compose_service": "vllm-rerank",
        "port": RERANK_PORT,
        "health_path": "/health",
        "needs_gpu": True,
        "model_subdir": "kure-reranker-nano",
        "revision": "8514b9e113f3b27c441ed9c2b50f81d80388b2fd",
    },
    "parse": {
        "compose_service": "vllm-parse",
        "port": OCR_PORT,
        "health_path": "/health",
        "needs_gpu": True,
        "model_subdir": "nemotron-3.5-parse",
        "revision": "4035ffb1d8f8bafcdb867dfaf6f7514f101464f9",
    },
}

SERVICE_ALIASES: dict[str, str] = {
    "tools": "tools",
    "doc-tools": "tools",
    "embed": "embed",
    "vllm-embed": "embed",
    "rerank": "rerank",
    "vllm-rerank": "rerank",
    "parse": "parse",
    "ocr": "parse",
    "vllm-parse": "parse",
}


def normalize_services(services: str | Iterable[str] = "all") -> list[str]:
    if isinstance(services, str):
        items = [s.strip().lower() for s in services.split(",") if s.strip()]
    else:
        items = [str(s).strip().lower() for s in services if str(s).strip()]
    if not items:
        raise ComposeError("기동할 서비스가 비어 있습니다 (예: 'all', 'tools', 'models', ['tools', 'embed'])")

    expanded: list[str] = []
    for item in items:
        if item == "all":
            expanded.extend(["tools", "embed", "rerank", "parse"])
        elif item == "models":
            expanded.extend(["embed", "rerank", "parse"])
        elif item in SERVICE_ALIASES:
            expanded.append(SERVICE_ALIASES[item])
        else:
            valid = "all, tools, models, embed, rerank, parse(ocr)"
            raise ComposeError(f"알 수 없는 서비스입니다: {item!r} (가능: {valid})")

    order = ["tools", "embed", "rerank", "parse"]
    chosen = set(expanded)
    return [s for s in order if s in chosen]


def _docker_assets_dir() -> Path:
    return Path(__file__).resolve().parent / "docker"


def sync_runtime_dir(runtime_dir: str | Path | None = None) -> Path:
    src_root = _docker_assets_dir()
    if not (src_root / "compose.yaml").exists():
        raise ComposeError(f"내장 docker 리소스를 찾을 수 없습니다: {src_root}")

    dest_root = Path(runtime_dir) if runtime_dir is not None else DEFAULT_RUNTIME_DIR
    dest_root.mkdir(parents=True, exist_ok=True)

    for src in src_root.rglob("*"):
        if src.is_dir():
            continue
        rel = src.relative_to(src_root)
        if "__pycache__" in rel.parts or rel.suffix == ".pyc":
            continue
        dst = dest_root / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        data = src.read_bytes()
        if not dst.exists() or dst.read_bytes() != data:
            dst.write_bytes(data)
    return dest_root


def check_docker() -> tuple[bool, str]:
    if shutil.which("docker") is None:
        return False, "docker CLI를 찾을 수 없습니다 (Docker Desktop 또는 Docker Engine 설치 필요)"
    try:
        info = subprocess.run(["docker", "info", "--format", "{{.ServerVersion}}"], capture_output=True, text=True, timeout=15)
        if info.returncode != 0:
            msg = (info.stderr or info.stdout).strip().splitlines()[-1:] or ["데몬 응답 없음"]
            return False, f"Docker 데몬이 실행 중이 아닙니다: {msg[0]}"
        comp = subprocess.run(["docker", "compose", "version", "--short"], capture_output=True, text=True, timeout=10)
        if comp.returncode != 0:
            return False, "docker compose 플러그인을 사용할 수 없습니다"
    except subprocess.TimeoutExpired:
        return False, "Docker 응답 시간이 초과되었습니다"
    except Exception as e:
        return False, f"docker 실행 오류: {e}"
    return True, f"Docker {info.stdout.strip()} / Compose {comp.stdout.strip()}"


def list_gpus() -> dict[str, tuple[str, int]]:
    if shutil.which("nvidia-smi") is None:
        return {}
    try:
        r = subprocess.run(
            ["nvidia-smi", "--query-gpu=index,name,memory.total", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=10,
        )
    except Exception:
        return {}
    if r.returncode != 0:
        return {}
    gpus: dict[str, tuple[str, int]] = {}
    for line in r.stdout.splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) >= 3:
            try:
                gpus[parts[0]] = (parts[1], int(float(parts[2])))
            except ValueError:
                continue
    return gpus


def detect_gpu(gpu_id: str | None = None) -> tuple[str | None, int | None]:
    gpus = list_gpus()
    if not gpus:
        return None, None
    if gpu_id is None:
        return next(iter(gpus.values()))
    if gpu_id not in gpus:
        raise ComposeError(f"요청한 GPU 인덱스({gpu_id!r})를 찾을 수 없습니다 (감지된 GPU: {list(gpus.keys())})")
    return gpus[gpu_id]


def default_gpu_utils(vram_mb: int | None) -> dict[str, float]:
    if vram_mb is None or vram_mb >= 40_000:
        return {"embed": 0.08, "rerank": 0.04, "parse": 0.10}
    if vram_mb >= 20_000:
        return {"embed": 0.16, "rerank": 0.08, "parse": 0.20}
    return {"embed": 0.22, "rerank": 0.12, "parse": 0.34}


def check_http_health(url: str, timeout: float = 3.0) -> tuple[bool, str]:
    try:
        req = urllib.request.Request(url, method="GET")
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            body = resp.read(512).decode("utf-8", "replace").strip()
            return 200 <= resp.status < 300, body[:160] or f"HTTP {resp.status}"
    except urllib.error.HTTPError as e:
        return False, f"HTTP {e.code}"
    except Exception as e:
        return False, str(getattr(e, "reason", e))


def _service_health_url(name: str, config: RagConfig) -> str:
    if name == "tools":
        return config.tools_url.rstrip("/") + "/health"
    if name == "embed":
        return config.embed_url.rstrip("/") + "/health"
    if name == "rerank":
        return config.rerank_url.rstrip("/") + "/health"
    if name == "parse":
        base = config.ocr_url.rstrip("/")
        if base.endswith("/v1"):
            base = base[:-3]
        return base + "/health"
    raise ComposeError(f"알 수 없는 서비스: {name}")


def _compose_base_cmd(runtime_dir: Path, profiles: Iterable[str] = ()) -> list[str]:
    cmd = ["docker", "compose", "-p", PROJECT_NAME, "-f", str(runtime_dir / "compose.yaml")]
    env_file = runtime_dir / ".env"
    if env_file.exists():
        cmd += ["--env-file", str(env_file)]
    for prof in profiles:
        cmd += ["--profile", prof]
    return cmd


def _run_compose(
    cmd: list[str],
    *,
    capture: bool = False,
    extra_env: dict[str, str] | None = None,
) -> subprocess.CompletedProcess:
    env = {**os.environ, **extra_env} if extra_env else None
    try:
        return subprocess.run(
            cmd,
            capture_output=capture,
            text=True,
            encoding="utf-8",
            errors="replace",
            check=False,
            env=env,
        )
    except FileNotFoundError:
        raise ComposeError("docker CLI를 찾을 수 없습니다") from None


def _is_local_model_ready(models_root: Path, service_name: str) -> bool:
    spec = SERVICE_SPECS[service_name]
    subdir = spec["model_subdir"]
    rev = spec["revision"]
    if not subdir:
        return True
    d = models_root / subdir
    if not d.is_dir():
        return False
    if rev and (d / f".rag-ready-{rev}").is_file():
        return True
    has_config = (d / "config.json").is_file()
    has_tokenizer = (d / "tokenizer.json").is_file() or (d / "tokenizer_config.json").is_file()
    has_weights = (
        (d / "model.safetensors.index.json").is_file()
        or any(d.glob("*.safetensors"))
        or any(d.glob("*.bin"))
    )
    return has_config and has_tokenizer and has_weights


def _dotenv_literal(val: str) -> str:
    escaped = val.replace("\\", "\\\\").replace("'", "\\'")
    return f"'{escaped}'"


def _write_env_file(
    runtime_dir: Path,
    *,
    gpu_id: str,
    gpu_utils: dict[str, float],
    models_dir: str | Path | None,
    fetch_models: list[str],
) -> tuple[Path, dict[str, str]]:
    skip_fetch = "0"
    if models_dir is not None:
        mp = Path(models_dir).expanduser().resolve()
        if not mp.exists():
            mp.mkdir(parents=True, exist_ok=True)
        models_mount = mp.as_posix()
        if fetch_models and all(_is_local_model_ready(mp, m) for m in fetch_models):
            skip_fetch = "1"
    else:
        models_mount = "shyrag_models"

    env_map = {
        "RAG_GPU_ID": gpu_id,
        "RAG_EMBED_GPU_UTIL": f"{gpu_utils['embed']:.2f}",
        "RAG_RERANK_GPU_UTIL": f"{gpu_utils['rerank']:.2f}",
        "RAG_PARSE_GPU_UTIL": f"{gpu_utils['parse']:.2f}",
        "RAG_MODELS_MOUNT": models_mount,
        "RAG_FETCH_MODELS": ",".join(fetch_models),
        "RAG_SKIP_FETCH": skip_fetch,
    }
    lines = [f"{k}={_dotenv_literal(v)}" for k, v in env_map.items()]
    env_file = runtime_dir / ".env"
    env_file.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return env_file, env_map


def _wait_healthy(name: str, url: str, timeout: int) -> None:
    deadline = time.monotonic() + timeout
    last_detail = ""
    while time.monotonic() < deadline:
        ok, detail = check_http_health(url, timeout=3.0)
        if ok:
            return
        last_detail = detail
        time.sleep(2.0)
    raise ComposeError(f"{name} 서비스({url})가 {timeout}초 안에 준비되지 않았습니다 (마지막 상태: {last_detail})")


def _container_states(runtime_dir: Path) -> dict[str, str]:
    if not (runtime_dir / "compose.yaml").exists():
        return {}
    cmd = _compose_base_cmd(runtime_dir, profiles=["all"]) + ["ps", "--all", "--format", "json"]
    r = _run_compose(cmd, capture=True)
    if r.returncode != 0 or not r.stdout.strip():
        return {}
    out: dict[str, str] = {}
    text = r.stdout.strip()
    try:
        rows = json.loads(text) if text.startswith("[") else [json.loads(ln) for ln in text.splitlines() if ln.strip()]
    except json.JSONDecodeError:
        return {}
    for row in rows:
        svc = row.get("Service") or row.get("Name")
        state = str(row.get("State") or "unknown").lower()
        if svc:
            out[svc] = state
    return out


def up(
    services: str | Iterable[str] = "all",
    *,
    models_dir: str | Path | None = None,
    gpu_id: str = "0",
    gpu_utils: dict[str, float] | None = None,
    reuse_existing: bool = True,
    build: bool = True,
    wait: bool = True,
    timeout: int = 900,
    config: RagConfig | None = None,
    runtime_dir: str | Path | None = None,
) -> list[ServiceStatus]:
    cfg = resolve_config(config)
    want = normalize_services(services)

    to_start: list[str] = []
    for name in want:
        url = _service_health_url(name, cfg)
        if reuse_existing and check_http_health(url, timeout=2.0)[0]:
            continue
        to_start.append(name)

    if not to_start:
        return status(config=cfg, runtime_dir=runtime_dir)

    docker_ok, docker_detail = check_docker()
    if not docker_ok:
        raise ComposeError(docker_detail)

    gpu_services = [s for s in to_start if SERVICE_SPECS[s]["needs_gpu"]]
    gpu_name, vram_mb = detect_gpu(gpu_id) if gpu_services else (None, None)
    if gpu_services and gpu_name is None:
        raise ComposeError(
            f"GPU 모델 서비스({', '.join(gpu_services)})를 띄우려면 NVIDIA GPU와 nvidia-smi가 필요합니다. "
            "CPU 환경에서는 shyrag.compose.up('tools')로 doc-tools만 기동하세요."
        )

    utils = default_gpu_utils(vram_mb)
    if gpu_utils:
        for k, v in gpu_utils.items():
            key = SERVICE_ALIASES.get(k, k)
            if key in utils:
                utils[key] = float(v)

    rdir = sync_runtime_dir(runtime_dir)
    _, env_map = _write_env_file(
        rdir,
        gpu_id=gpu_id,
        gpu_utils=utils,
        models_dir=models_dir,
        fetch_models=gpu_services,
    )

    if "tools" in to_start:
        cmd = _compose_base_cmd(rdir, profiles=["tools"]) + ["up", "-d"]
        if build:
            cmd.append("--build")
        cmd.append("doc-tools")
        r = _run_compose(cmd, extra_env=env_map)
        if r.returncode != 0:
            raise ComposeError("doc-tools 컨테이너 기동에 실패했습니다")
        if wait:
            _wait_healthy("tools", _service_health_url("tools", cfg), min(timeout, 180))

    if gpu_services:
        if env_map["RAG_SKIP_FETCH"] != "1":
            fetch_cmd = _compose_base_cmd(rdir, profiles=["models"]) + ["run", "--rm", "model-fetch"]
            r = _run_compose(fetch_cmd, extra_env=env_map)
            if r.returncode != 0:
                raise ComposeError("model-fetch 모델 다운로드에 실패했습니다")

        for idx, name in enumerate(gpu_services):
            svc = SERVICE_SPECS[name]["compose_service"]
            cmd = _compose_base_cmd(rdir, profiles=[name]) + ["up", "-d", "--no-deps"]
            if build and name == "parse":
                cmd.append("--build")
            cmd.append(svc)
            r = _run_compose(cmd, extra_env=env_map)
            if r.returncode != 0:
                raise ComposeError(f"{svc} 컨테이너 기동에 실패했습니다")
            is_last = idx == len(gpu_services) - 1
            if wait or not is_last:
                _wait_healthy(name, _service_health_url(name, cfg), timeout)

    return status(config=cfg, runtime_dir=rdir)


def down(*, remove_volumes: bool = False, runtime_dir: str | Path | None = None) -> None:
    docker_ok, docker_detail = check_docker()
    if not docker_ok:
        raise ComposeError(docker_detail)
    rdir = sync_runtime_dir(runtime_dir)
    cmd = _compose_base_cmd(rdir, profiles=["all"]) + ["down"]
    if remove_volumes:
        cmd.append("-v")
    r = _run_compose(cmd)
    if r.returncode != 0:
        raise ComposeError("docker compose down 실행에 실패했습니다")


def status(config: RagConfig | None = None, *, runtime_dir: str | Path | None = None) -> list[ServiceStatus]:
    cfg = resolve_config(config)
    rdir = Path(runtime_dir) if runtime_dir is not None else DEFAULT_RUNTIME_DIR
    states = _container_states(rdir)
    out: list[ServiceStatus] = []
    for name, spec in SERVICE_SPECS.items():
        url = _service_health_url(name, cfg)
        healthy, detail = check_http_health(url, timeout=2.0)
        cstate = states.get(spec["compose_service"], "external" if healthy else "not_created")
        out.append(ServiceStatus(name=name, url=url, container_state=cstate, healthy=healthy, detail=detail))
    return out


def logs(
    service: str | None = None,
    *,
    tail: int = 100,
    follow: bool = False,
    runtime_dir: str | Path | None = None,
) -> str:
    docker_ok, docker_detail = check_docker()
    if not docker_ok:
        raise ComposeError(docker_detail)
    rdir = sync_runtime_dir(runtime_dir)
    cmd = _compose_base_cmd(rdir, profiles=["all"]) + ["logs", f"--tail={tail}"]
    if follow:
        cmd.append("-f")
    if service:
        key = SERVICE_ALIASES.get(service.strip().lower())
        if not key:
            raise ComposeError(f"알 수 없는 서비스입니다: {service!r}")
        cmd.append(SERVICE_SPECS[key]["compose_service"])
    r = _run_compose(cmd, capture=not follow)
    if r.returncode != 0:
        raise ComposeError(f"로그 조회 실패: {(r.stderr or '').strip()}")
    return r.stdout or ""


def doctor(config: RagConfig | None = None, *, runtime_dir: str | Path | None = None) -> DoctorReport:
    docker_ok, docker_detail = check_docker()
    gpu_name, vram_mb = detect_gpu(None)
    services = status(config=config, runtime_dir=runtime_dir)
    return DoctorReport(
        docker_ok=docker_ok,
        docker_detail=docker_detail,
        gpu_name=gpu_name,
        gpu_vram_mb=vram_mb,
        services=services,
    )
