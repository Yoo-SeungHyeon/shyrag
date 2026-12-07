from __future__ import annotations

import http.client
import json
import math
import time
import urllib.error
import urllib.request
from typing import Mapping, Sequence

from shyrag.config import RagConfig, resolve_config
from shyrag.errors import EmbedError
from shyrag.types import Chunk, EmbeddedChunk

MODEL = "nlpai-lab/KURE-v3"
SERVED_MODEL = "kure-v3"
DIM = 2048
MAX_TOKENS = 8192
PASSAGE_PREFIX = "passage: "
QUERY_PREFIX = "query: "
BATCH_ITEMS = 16
BATCH_TOKENS = 7_500
RETRIES = 3
RETRY_CODES = {408, 429}


def count_tokens(
    text: str,
    *,
    config: RagConfig | None = None,
    embed_url: str | None = None,
) -> int:
    cfg = resolve_config(config)
    url = (embed_url or cfg.embed_url).rstrip("/")
    r = _post(url, "/tokenize", {"model": SERVED_MODEL, "prompt": PASSAGE_PREFIX + text}, timeout=cfg.embed_timeout)
    try:
        return int(r["count"])
    except (KeyError, TypeError, ValueError):
        raise EmbedError(f"토큰 수 응답 형식이 다릅니다: {str(r)[:120]}") from None


def embed_query(
    text: str,
    *,
    config: RagConfig | None = None,
    embed_url: str | None = None,
) -> list[float]:
    cfg = resolve_config(config)
    url = (embed_url or cfg.embed_url).rstrip("/")
    q = text.strip()
    if not q:
        raise EmbedError("빈 질문은 임베딩할 수 없습니다")
    return _embed_batch(url, [QUERY_PREFIX + q], timeout=cfg.embed_timeout)[0]


def embed_texts(
    texts: Sequence[str],
    *,
    config: RagConfig | None = None,
    embed_url: str | None = None,
) -> list[list[float]]:
    if not texts:
        return []
    cfg = resolve_config(config)
    url = (embed_url or cfg.embed_url).rstrip("/")

    counted: list[tuple[int, str, int]] = []
    over: list[tuple[int, int]] = []
    for idx, t in enumerate(texts):
        n = count_tokens(t, config=cfg, embed_url=url)
        if n > MAX_TOKENS:
            over.append((idx + 1, n))
        else:
            counted.append((idx, t, n))
    if over:
        raise EmbedError(
            f"토큰 한도({MAX_TOKENS})를 넘는 항목 {len(over)}개: "
            + ", ".join(f"{i}번 {n}토큰" for i, n in over[:5])
        )

    out: list[list[float] | None] = [None] * len(texts)
    for batch in _batches(counted):
        vecs = _embed_batch(url, [PASSAGE_PREFIX + t for _, t, _ in batch], timeout=cfg.embed_timeout)
        for (idx, _, _), v in zip(batch, vecs):
            out[idx] = v
    return out


def embed_chunks(
    chunks: Sequence[Chunk],
    *,
    config: RagConfig | None = None,
    embed_url: str | None = None,
    cache: Mapping[str, list[float]] | None = None,
) -> list[EmbeddedChunk]:
    if not chunks:
        return []
    cfg = resolve_config(config)
    url = (embed_url or cfg.embed_url).rstrip("/")

    result: list[EmbeddedChunk | None] = [None] * len(chunks)
    todo: list[tuple[int, Chunk, int]] = []
    over: list[tuple[int, int]] = []

    for idx, ch in enumerate(chunks):
        if cache is not None and ch.text_hash in cache:
            vec = cache[ch.text_hash]
            _validate_vector(vec, idx)
            result[idx] = EmbeddedChunk(chunk=ch, embedding=list(vec), model=MODEL, tokens=None)
            continue
        n = count_tokens(ch.text, config=cfg, embed_url=url)
        if n > MAX_TOKENS:
            over.append((ch.chunk_no, n))
        else:
            todo.append((idx, ch, n))

    if over:
        raise EmbedError(
            f"토큰 한도({MAX_TOKENS})를 넘는 청크 {len(over)}개: "
            + ", ".join(f"{no}번 {n}토큰" for no, n in over[:5])
        )

    for batch in _batches(todo):
        vecs = _embed_batch(url, [PASSAGE_PREFIX + ch.text for _, ch, _ in batch], timeout=cfg.embed_timeout)
        for (idx, ch, tok), v in zip(batch, vecs):
            result[idx] = EmbeddedChunk(chunk=ch, embedding=v, model=MODEL, tokens=tok)

    return result


def to_halfvec(vec: Sequence[float]) -> str:
    return "[" + ",".join(f"{x:.6g}" for x in vec) + "]"


def _batches(items: list[tuple[int, object, int]]) -> list[list[tuple[int, object, int]]]:
    out: list[list[tuple[int, object, int]]] = []
    size = 0
    for item in items:
        n = item[2]
        if not out or len(out[-1]) >= BATCH_ITEMS or size + n > BATCH_TOKENS:
            out.append([])
            size = 0
        out[-1].append(item)
        size += n
    return out


def _validate_vector(v: object, idx: int) -> None:
    if not isinstance(v, (list, tuple)) or len(v) != DIM or not all(type(x) in (int, float) and math.isfinite(x) for x in v):
        raise EmbedError(f"임베딩 응답의 {idx}번 벡터가 {DIM}개의 유한한 수가 아닙니다")


def _embed_batch(url: str, inputs: list[str], *, timeout: int) -> list[list[float]]:
    data = _post(url, "/v1/embeddings", {"model": SERVED_MODEL, "input": inputs}, timeout=timeout).get("data")
    n = len(inputs)
    if not isinstance(data, list) or len(data) != n:
        raise EmbedError(f"임베딩 응답 개수가 다릅니다: {len(data) if isinstance(data, list) else '형식 오류'} (기대 {n}개)")
    vecs: list[list[float] | None] = [None] * n
    for d in data:
        i, v = (d.get("index"), d.get("embedding")) if isinstance(d, dict) else (None, None)
        if type(i) is not int or not 0 <= i < n or vecs[i] is not None:
            raise EmbedError(f"임베딩 응답의 index 가 잘못됐습니다: {i!r}")
        _validate_vector(v, i)
        vecs[i] = [float(x) for x in v]
    return vecs


def _read_http_error(e: urllib.error.HTTPError) -> str:
    try:
        return e.read(4096).decode("utf-8", "replace")[:300]
    except Exception:
        return str(e.reason or "")
    finally:
        try:
            e.close()
        except Exception:
            pass


def _post(url: str, path: str, body: dict, *, timeout: int) -> dict:
    data = json.dumps(body, ensure_ascii=False).encode("utf-8")
    last: str | None = None
    for attempt in range(RETRIES):
        req = urllib.request.Request(url + path, data, {"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                out = json.load(r)
            if not isinstance(out, dict):
                raise ValueError("JSON 객체가 아님")
            return out
        except urllib.error.HTTPError as e:
            msg = _read_http_error(e)
            if e.code < 500 and e.code not in RETRY_CODES:
                raise EmbedError(f"임베딩 서버가 요청을 거부했습니다({e.code}): {msg}") from None
            last = f"{e.code} {msg}"
        except (urllib.error.URLError, http.client.HTTPException, OSError, ValueError) as e:
            last = str(getattr(e, "reason", e))
        if attempt + 1 < RETRIES:
            time.sleep(2**attempt)
    raise EmbedError(f"임베딩 서버({url})에 연결할 수 없습니다. (원인: {last})")
