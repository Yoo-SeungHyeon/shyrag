from __future__ import annotations

import json
import os
import shutil
import signal
import struct
import subprocess
import tempfile
import threading
import zipfile
from concurrent.futures import FIRST_EXCEPTION, ThreadPoolExecutor, wait
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path, PurePosixPath, PureWindowsPath
from urllib.parse import parse_qs, unquote, urlparse

PORT = int(os.environ.get("DOC_TOOLS_PORT", "8005"))
HOST = os.environ.get("DOC_TOOLS_HOST", "0.0.0.0")

RHWP = os.environ.get("DOC_TOOLS_RHWP", "rhwp")
SOFFICE = os.environ.get("DOC_TOOLS_SOFFICE", "soffice")
NODE = os.environ.get("DOC_TOOLS_NODE", "node")
HWP_SCRIPT = Path(__file__).resolve().parent / "hwp_parser" / "hwp_parse.mjs"
PACKAGE_JSON = Path(__file__).resolve().parent / "hwp_parser" / "package.json"

DEFAULT_WIDTH = 1664
MIN_WIDTH = 256
MAX_WIDTH = 4096
MAX_PROCS = max(1, min(os.cpu_count() or 4, 16))
MAX_PAGES_CEILING = 20_000
MAX_UPLOAD_BYTES = int(os.environ.get("DOC_TOOLS_MAX_UPLOAD_MB", "1024")) * 2**20
READ_TIMEOUT_SEC = int(os.environ.get("DOC_TOOLS_READ_TIMEOUT", "300"))
MAX_CONCURRENCY = max(1, int(os.environ.get("DOC_TOOLS_MAX_CONCURRENCY", "2")))

RHWP_PROC_PAGES = 30
RHWP_MAX_PAGES = 2000
RHWP_SEC = 120
RHWP_PAGE_SEC = 3
HWP_TIMEOUT = 3600
WORD_SEC = 120
WORD_PER_10MB = 60
WORD_DOCX_TIMEOUT = 600
CHUNK_SIZE = 1024 * 1024

_WORK_SEM = threading.BoundedSemaphore(MAX_CONCURRENCY)
_HEALTH_LOCK = threading.Lock()
_CACHED_HEALTH: dict | None = None


def _safe_filename(raw: str | None, default: str) -> str:
    if not raw:
        return default
    name = PureWindowsPath(unquote(raw)).name
    name = PurePosixPath(name).name
    if not name or name in (".", ".."):
        return default
    if len(name) > 200:
        ext = Path(name).suffix[:16]
        name = name[: 200 - len(ext)] + ext
    return name


def _clamp_int(raw: str, *, lo: int, hi: int, name: str) -> int:
    try:
        v = int(raw)
    except ValueError:
        raise ValueError(f"{name} 파라미터가 정수가 아닙니다: {raw!r}") from None
    if v < lo or v > hi:
        raise ValueError(f"{name} 파라미터는 {lo}~{hi} 범위여야 합니다 (받은 값: {v})")
    return v


def _kill_proc(proc: subprocess.Popen) -> None:
    try:
        if os.name == "posix":
            os.killpg(proc.pid, signal.SIGKILL)
        else:
            proc.kill()
    except ProcessLookupError:
        pass
    except Exception:
        try:
            proc.kill()
        except Exception:
            pass


def _run_subprocess(cmd: list[str], *, timeout: float, env: dict[str, str] | None = None) -> tuple[int, bytes, bytes]:
    kwargs: dict = {"stdout": subprocess.PIPE, "stderr": subprocess.PIPE}
    if env is not None:
        kwargs["env"] = env
    if os.name == "posix":
        kwargs["start_new_session"] = True
    with subprocess.Popen(cmd, **kwargs) as proc:
        try:
            out, err = proc.communicate(timeout=timeout)
        except subprocess.TimeoutExpired:
            _kill_proc(proc)
            try:
                proc.communicate(timeout=5)
            except Exception:
                pass
            raise
        return proc.returncode, out, err


def _png_width(png: Path) -> int:
    with png.open("rb") as f:
        header = f.read(24)
    if len(header) < 24 or header[:8] != b"\x89PNG\r\n\x1a\n":
        raise ValueError(f"유효한 PNG 파일이 아닙니다: {png.name}")
    width, _ = struct.unpack(">II", header[16:24])
    return int(width)


def _page_width(tree: Path) -> float:
    return float(json.loads(tree.read_text(encoding="utf-8"))["bbox"]["w"])


def _scale(page_w: float, width: int) -> float:
    return (width - 0.5) / page_w


def _page_list(nums: list[int], cap: int = 20) -> str:
    s = ", ".join(map(str, nums[:cap]))
    return f"{s} 외 {len(nums) - cap}쪽" if len(nums) > cap else s


def _rhwp(
    src: Path,
    work: Path,
    pages: list[int],
    scale: float,
    running: list[subprocess.Popen],
    failed: threading.Event,
) -> tuple[int, dict[int, tuple[Path, Path]]]:
    if failed.is_set():
        raise ValueError("다른 rhwp 실행이 실패해 그리지 않음")
    work.mkdir(parents=True, exist_ok=True)
    cmd = [
        RHWP, "export-png", str(src), "--json", "--scale", repr(scale),
        "-o", str(work), "--render-tree-output", str(work),
    ]
    for p in pages:
        cmd += ["-p", str(p)]
    env = {**os.environ, "RHWP_WEBFONT_OFFLINE": "1"}
    limit = int(RHWP_SEC * (1 + src.stat().st_size / 100e6) + RHWP_PAGE_SEC * len(pages))
    kwargs: dict = {"stdout": subprocess.PIPE, "stderr": subprocess.PIPE, "env": env}
    if os.name == "posix":
        kwargs["start_new_session"] = True
    with subprocess.Popen(cmd, **kwargs) as proc:
        running.append(proc)
        if failed.is_set():
            _kill_proc(proc)
        try:
            out, err = proc.communicate(timeout=limit)
        except subprocess.TimeoutExpired:
            _kill_proc(proc)
            try:
                proc.communicate(timeout=5)
            except Exception:
                pass
            raise ValueError(f"HWP 그리기(rhwp)가 {limit}초 안에 끝나지 않았습니다") from None
    if proc.returncode != 0:
        msg = err.decode("utf-8", "replace").strip()[-300:]
        raise ValueError(f"HWP 를 그리지 못했습니다(rhwp 코드 {proc.returncode}): {msg}")
    m = json.loads(out.decode("utf-8", "replace"))
    return m["pageCount"], {
        e["page"]: (work / Path(e["path"]).name, work / Path(e["renderTreePath"]).name)
        for e in m["pages"]
    }


def _rhwp_jobs(
    src: Path, work: Path, groups: dict[float, list[int]], procs: int
) -> tuple[int, dict[int, tuple[Path, Path]]]:
    jobs: list[tuple[Path, list[int], float]] = []
    workers = max(1, min(procs, MAX_PROCS))
    for scale, ps in groups.items():
        k = max(min(workers, -(-len(ps) // RHWP_PROC_PAGES)), -(-len(ps) // RHWP_MAX_PAGES), 1)
        jobs += [
            (work / str(len(jobs) + i), ps[i * len(ps) // k : (i + 1) * len(ps) // k], scale)
            for i in range(k)
        ]
    running: list[subprocess.Popen] = []
    failed = threading.Event()
    with ThreadPoolExecutor(min(len(jobs), workers)) as ex:
        futs = [ex.submit(_rhwp, src, *j, running, failed) for j in jobs]
        try:
            first = next((f.exception() for f in wait(futs, return_when=FIRST_EXCEPTION).done if f.exception()), None)
            if first:
                raise first
        except BaseException:
            failed.set()
            for p in list(running):
                _kill_proc(p)
            raise
    done = [f.result() for f in futs]
    return done[0][0], {p: v for _, d in done for p, v in d.items()}


def render_hwp_to_zip(
    src: Path,
    zip_out: Path,
    *,
    width: int = DEFAULT_WIDTH,
    procs: int = 4,
    max_pages: int = 10_000,
    layout_only: bool = False,
) -> int:
    with tempfile.TemporaryDirectory(prefix="rhwp-") as tmp:
        work = Path(tmp)
        n, first = _rhwp_jobs(src, work / "probe", {1.0: [0]}, procs)
        if not n:
            raise ValueError("HWP 에 쪽이 없습니다(rhwp 쪽 수 0)")
        if n > max_pages:
            raise ValueError(f"쪽 수 {n:,}쪽이 상한 {max_pages:,}쪽을 넘습니다")

        if layout_only:
            _, pages = _rhwp_jobs(src, work / "all", {1.0: list(range(n))}, procs)
        else:
            _, pages = _rhwp_jobs(src, work / "all", {_scale(_page_width(first[0][1]), width): list(range(n))}, procs)
            redo: dict[float, list[int]] = {}
            for p, (png, tree) in pages.items():
                if _png_width(png) != width:
                    redo.setdefault(_scale(_page_width(tree), width), []).append(p)
            if redo:
                pages |= _rhwp_jobs(src, work / "redo", redo, procs)[1]
                bad = [p + 1 for ps in redo.values() for p in ps if _png_width(pages[p][0]) != width]
                if bad:
                    raise ValueError(f"HWP 쪽 그림 가로가 {width}px 이 아닙니다: {_page_list(bad)}쪽")

        if len(pages) != n:
            raise ValueError(f"쪽 수가 맞지 않습니다: 원본 {n}쪽, 결과 {len(pages)}쪽")

        with zipfile.ZipFile(zip_out, "w", compression=zipfile.ZIP_STORED) as zf:
            zf.writestr("meta.json", json.dumps({"pages": n, "layout_only": layout_only}))
            for p in range(n):
                png, tree = pages[p]
                zf.write(tree, arcname=f"layout/{p + 1:04d}.json")
                if not layout_only:
                    zf.write(png, arcname=f"{p + 1:04d}.png")
    return n


def run_kordoc(src: Path) -> str:
    try:
        rc, out, err = _run_subprocess(
            [NODE, "--max-old-space-size=8192", str(HWP_SCRIPT), str(src)],
            timeout=HWP_TIMEOUT,
            env={**os.environ, "KORDOC_OFFLINE": "1"},
        )
    except subprocess.TimeoutExpired:
        raise ValueError(f"HWP 파싱(kordoc)이 {HWP_TIMEOUT}초 안에 끝나지 않았습니다") from None
    if rc != 0:
        msg = err.decode("utf-8", "replace").strip()[-500:]
        raise ValueError(f"HWP 를 파싱하지 못했습니다(kordoc 코드 {rc}): {msg}")
    return out.decode("utf-8", "replace")


def convert_word(src: Path, target_fmt: str, dest: Path) -> Path:
    size = src.stat().st_size
    limit = WORD_DOCX_TIMEOUT if target_fmt == "docx" else WORD_SEC + WORD_PER_10MB * size / (10 * 1024 * 1024)
    with tempfile.TemporaryDirectory(prefix="soffice-") as work:
        cmd = [
            SOFFICE,
            f"-env:UserInstallation={Path(work, 'profile').as_uri()}",
            "--headless",
            "--convert-to",
            target_fmt,
            "--outdir",
            work,
            str(src),
        ]
        try:
            rc, out, err = _run_subprocess(cmd, timeout=limit)
        except subprocess.TimeoutExpired:
            raise ValueError(f"Word → {target_fmt} 변환이 {int(limit)}초 안에 끝나지 않았습니다") from None
        out_path = Path(work, f"{src.stem}.{target_fmt}")
        if rc != 0 or not out_path.exists():
            msg = (err.decode("utf-8", "replace") or out.decode("utf-8", "replace")).strip()[-300:]
            raise ValueError(f"Word 를 {target_fmt} 로 바꾸지 못했습니다(코드 {rc}): {msg}")
        shutil.move(str(out_path), str(dest))
    return dest


def _tool_version(cmd: list[str]) -> str:
    try:
        rc, out, err = _run_subprocess(cmd, timeout=15)
        text = (out.decode("utf-8", "replace") or err.decode("utf-8", "replace")).strip()
        return text.splitlines()[0] if text else f"code={rc}"
    except Exception as e:
        return f"error: {e}"


def _kordoc_version() -> str:
    try:
        data = json.loads(PACKAGE_JSON.read_text(encoding="utf-8"))
        return str(data.get("dependencies", {}).get("kordoc", "unknown"))
    except Exception:
        return "unknown"


def get_health_info() -> dict:
    global _CACHED_HEALTH
    if _CACHED_HEALTH is not None:
        return _CACHED_HEALTH
    with _HEALTH_LOCK:
        if _CACHED_HEALTH is None:
            _CACHED_HEALTH = {
                "ok": True,
                "rhwp": _tool_version([RHWP, "--version"]),
                "kordoc": _kordoc_version(),
                "soffice": _tool_version([SOFFICE, "--version"]),
                "node": _tool_version([NODE, "--version"]),
            }
        return _CACHED_HEALTH


class DocToolsHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def setup(self) -> None:
        super().setup()
        self.connection.settimeout(READ_TIMEOUT_SEC)

    def log_message(self, format: str, *args) -> None:
        print(f"[doc-tools] {self.address_string()} - {format % args}", flush=True)

    def _send_json(self, status: int, payload: dict, *, close: bool = False) -> None:
        raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        if close:
            self.close_connection = True
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        if close:
            self.send_header("Connection", "close")
        self.end_headers()
        self.wfile.write(raw)

    def _send_file(self, path: Path, content_type: str) -> None:
        size = path.stat().st_size
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(size))
        self.end_headers()
        with path.open("rb") as f:
            while chunk := f.read(CHUNK_SIZE):
                self.wfile.write(chunk)

    def _save_body(self, dest: Path) -> None:
        length_str = self.headers.get("Content-Length")
        if length_str is None:
            raise ValueError("Content-Length 헤더가 필요합니다")
        try:
            remaining = int(length_str)
        except ValueError:
            raise ValueError(f"잘못된 Content-Length 헤더: {length_str!r}") from None
        if remaining <= 0:
            raise ValueError("빈 요청 본문입니다")
        if remaining > MAX_UPLOAD_BYTES:
            raise ValueError(f"요청 파일 크기가 서버 상한({MAX_UPLOAD_BYTES // 2**20:,}MB)을 넘습니다")
        with dest.open("wb") as f:
            while remaining > 0:
                buf = self.rfile.read(min(CHUNK_SIZE, remaining))
                if not buf:
                    raise ValueError("요청 본문이 중간에 끊겼습니다")
                f.write(buf)
                remaining -= len(buf)

    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        if parsed.path == "/health":
            self._send_json(HTTPStatus.OK, get_health_info())
            return
        self._send_json(HTTPStatus.NOT_FOUND, {"error": f"알 수 없는 경로: {parsed.path}"}, close=True)

    def do_POST(self) -> None:
        parsed = urlparse(self.path)
        qs = parse_qs(parsed.query)
        response_started = False
        try:
            if parsed.path not in ("/hwp/render", "/hwp/kordoc", "/word/to-pdf", "/word/to-docx"):
                self._send_json(HTTPStatus.NOT_FOUND, {"error": f"알 수 없는 경로: {parsed.path}"}, close=True)
                return

            if parsed.path == "/hwp/render":
                width = _clamp_int(qs.get("width", [str(DEFAULT_WIDTH)])[0], lo=MIN_WIDTH, hi=MAX_WIDTH, name="width")
                procs = _clamp_int(qs.get("procs", ["4"])[0], lo=1, hi=MAX_PROCS, name="procs")
                max_pages = _clamp_int(qs.get("max_pages", ["10000"])[0], lo=1, hi=MAX_PAGES_CEILING, name="max_pages")
                layout_only = qs.get("layout_only", ["false"])[0].lower() in ("1", "true", "yes")

            with tempfile.TemporaryDirectory(prefix="req-") as tmp:
                tmp_dir = Path(tmp)
                if parsed.path == "/hwp/render":
                    name = _safe_filename(self.headers.get("X-Filename"), "input.hwp")
                    src = tmp_dir / name
                    self._save_body(src)
                    zip_out = tmp_dir / "result.zip"
                    with _WORK_SEM:
                        render_hwp_to_zip(src, zip_out, width=width, procs=procs, max_pages=max_pages, layout_only=layout_only)
                    response_started = True
                    self._send_file(zip_out, "application/zip")
                    return

                if parsed.path == "/hwp/kordoc":
                    name = _safe_filename(self.headers.get("X-Filename"), "input.hwp")
                    src = tmp_dir / name
                    self._save_body(src)
                    with _WORK_SEM:
                        md = run_kordoc(src).encode("utf-8")
                    response_started = True
                    self.send_response(HTTPStatus.OK)
                    self.send_header("Content-Type", "text/markdown; charset=utf-8")
                    self.send_header("Content-Length", str(len(md)))
                    self.end_headers()
                    self.wfile.write(md)
                    return

                if parsed.path == "/word/to-pdf":
                    name = _safe_filename(self.headers.get("X-Filename"), "input.docx")
                    src = tmp_dir / name
                    self._save_body(src)
                    with _WORK_SEM:
                        out_pdf = convert_word(src, "pdf", tmp_dir / "converted.pdf")
                    response_started = True
                    self._send_file(out_pdf, "application/pdf")
                    return

                if parsed.path == "/word/to-docx":
                    name = _safe_filename(self.headers.get("X-Filename"), "input.doc")
                    src = tmp_dir / name
                    self._save_body(src)
                    with _WORK_SEM:
                        out_docx = convert_word(src, "docx", tmp_dir / "converted.docx")
                    response_started = True
                    self._send_file(
                        out_docx,
                        "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
                    )
                    return
        except ValueError as e:
            if not response_started:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(e)}, close=True)
        except Exception as e:
            if not response_started:
                self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": f"{type(e).__name__}: {e}"}, close=True)


def main() -> None:
    info = get_health_info()
    print(f"[doc-tools] versions: {info}", flush=True)
    server = ThreadingHTTPServer((HOST, PORT), DocToolsHandler)
    print(f"[doc-tools] listening on http://{HOST}:{PORT}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
