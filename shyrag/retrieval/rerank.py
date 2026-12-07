from __future__ import annotations

import http.client
import json
import math
import time
import urllib.error
import urllib.request
from typing import Any, Sequence

from shyrag.config import RagConfig, resolve_config
from shyrag.errors import RerankError
from shyrag.types import Chunk, EmbeddedChunk

SERVED_MODEL = "kure-reranker-nano"
RETRIES = 2


def score_pairs(
    query: str,
    texts: Sequence[str],
    *,
    config: RagConfig | None = None,
    rerank_url: str | None = None,
) -> list[float]:
    if not texts:
        return []
    cfg = resolve_config(config)
    url = (rerank_url or cfg.rerank_url).rstrip("/")
    body = json.dumps({"model": SERVED_MODEL, "query": query, "documents": list(texts)}, ensure_ascii=False).encode("utf-8")
    last: str | None = None
    for attempt in range(RETRIES):
        req = urllib.request.Request(url + "/rerank", body, {"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=cfg.rerank_timeout) as r:
                data = json.load(r)
            return _parse(data.get("results") if isinstance(data, dict) else None, len(texts))
        except RerankError:
            raise
        except urllib.error.HTTPError as e:
            last = f"{e.code} {_read_http_error(e)}"
            if e.code < 500:
                break
        except (urllib.error.URLError, http.client.HTTPException, OSError, ValueError) as e:
            last = str(getattr(e, "reason", e))
        if attempt + 1 < RETRIES:
            time.sleep(1 + attempt)
    raise RerankError(f"리랭크 서버({url})를 쓰지 못했습니다: {last}")


def rerank(
    query: str,
    items: Sequence[dict[str, Any] | Chunk | EmbeddedChunk],
    top_k: int = 5,
    *,
    text_key: str = "text",
    config: RagConfig | None = None,
    rerank_url: str | None = None,
) -> list[dict[str, Any]]:
    if not items or top_k <= 0:
        return []
    rows = [_as_row(it, text_key) for it in items]
    try:
        sc = score_pairs(query, [r[text_key] for r in rows], config=config, rerank_url=rerank_url)
    except RerankError as e:
        note = f"리랭크하지 못해 1차 검색 순서입니다: {e}"
        return [{**r, "score": r.get("score"), "note": note} for r in rows[:top_k]]
    order = sorted(range(len(rows)), key=lambda i: -sc[i])
    return [{**rows[i], "score": sc[i]} for i in order[:top_k]]


def _read_http_error(e: urllib.error.HTTPError) -> str:
    try:
        return e.read(4096).decode("utf-8", "replace")[:200]
    except Exception:
        return str(e.reason or "")
    finally:
        try:
            e.close()
        except Exception:
            pass


def _as_row(item: dict[str, Any] | Chunk | EmbeddedChunk, text_key: str) -> dict[str, Any]:
    if isinstance(item, EmbeddedChunk):
        d = item.chunk.to_dict()
        d.setdefault(text_key, d["text"])
        return d
    if isinstance(item, Chunk):
        d = item.to_dict()
        d.setdefault(text_key, d["text"])
        return d
    if text_key not in item:
        raise ValueError(f"후보 항목에 '{text_key}' 키가 없습니다")
    return dict(item)


def _parse(res: object, n: int) -> list[float]:
    if not isinstance(res, list) or len(res) != n:
        raise RerankError(f"응답 개수가 다릅니다 ({len(res) if isinstance(res, list) else '형식 오류'} / {n})")
    out: list[float | None] = [None] * n
    for x in res:
        i = x.get("index") if isinstance(x, dict) else None
        s = x.get("relevance_score") if isinstance(x, dict) else None
        if not isinstance(i, int) or isinstance(i, bool) or not 0 <= i < n or out[i] is not None:
            raise RerankError(f"응답의 index 가 잘못됐습니다: {i!r}")
        if isinstance(s, bool) or not isinstance(s, (int, float)) or not math.isfinite(s):
            raise RerankError(f"점수가 수가 아닙니다: {s!r}")
        out[i] = float(s)
    return out
