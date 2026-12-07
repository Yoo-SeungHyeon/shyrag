from __future__ import annotations

import bisect
import itertools
import logging
import re
from pathlib import Path

from PIL import Image

from shyrag.errors import ParseError
from shyrag.types import Box, Page

log = logging.getLogger(__name__)

KEEP = re.compile(r"[0-9A-Za-z가-힣]+")
ALIGN_MAX_PAGES = 40
TITLE_MAX = 50


def page_list(nums: list[int], cap: int = 20) -> str:
    s = ", ".join(map(str, nums[:cap]))
    return f"{s} 외 {len(nums) - cap}쪽" if len(nums) > cap else s


def is_blank_png(png: Path) -> bool:
    with Image.open(png) as im:
        darkest, _ = im.convert("L").getextrema()
    return darkest > 250


def build_pages(raw_pages: list[tuple[str, list[tuple]]], warnings: list[str]) -> list[Page]:
    pages: list[Page] = []
    empty: list[int] = []
    for no, (md, raw_boxes) in enumerate(raw_pages, start=1):
        boxes: list[Box] = []
        for box_no, b in enumerate(raw_boxes, start=1):
            text, x0, y0, x1, y1, block_kind, source = b
            if any(not 0.0 <= v <= 1.0 for v in (x0, y0, x1, y1)):
                raise ParseError(f"{no}쪽에 쪽 밖으로 나간 상자가 있습니다: {(x0, y0, x1, y1)}")
            boxes.append(
                Box(
                    box_no=box_no,
                    text=text,
                    x0=float(x0),
                    y0=float(y0),
                    x1=float(x1),
                    y1=float(y1),
                    block_kind=block_kind,
                    source=source,
                )
            )
        if not md.strip() and not boxes:
            empty.append(no)
        pages.append(Page(page=no, markdown=md, boxes=boxes))

    if empty:
        log.warning("글이 없는 쪽 %d개: %s", len(empty), empty[:20])
        suffix = " …" if len(empty) > 20 else ""
        warnings.append(
            f"글이 없는 쪽 {len(empty)}개(빈 쪽이거나 그림만 있는 쪽): "
            f"{', '.join(map(str, empty[:20]))}{suffix}"
        )
    return pages


def norm(s: str) -> str:
    s = re.sub(r"<!--.*?-->|</?[A-Za-z][^>]*>", " ", s)
    return "".join(KEEP.findall(s)).lower()


def align(lines: list[str], pages: list[str]) -> tuple[list[int], list[tuple[int, str]]]:
    if not pages:
        return [0] * len(lines), []

    full = "".join(pages)
    starts = list(itertools.accumulate((len(t) for t in pages), initial=0))
    norms = [norm(line) for line in lines]

    probes = {
        i: [n[:15], n[len(n) // 2 : len(n) // 2 + 15], n[-15:]] if len(n) > 15 else [n]
        for i, n in enumerate(norms)
        if len(n) >= 4
    }
    want: dict[int, set[str]] = {}
    for prs in probes.values():
        for pr in prs:
            want.setdefault(len(pr), set()).add(pr)

    occ: dict[str, list[int] | None] = {}
    for size, need in want.items():
        for x in range(len(full) - size + 1):
            pr = full[x : x + size]
            if pr in need:
                q = bisect.bisect_right(starts, x) - 1
                seen = occ.setdefault(pr, [])
                if seen is not None and (not seen or bisect.bisect_right(starts, seen[-1]) - 1 != q):
                    seen.append(x)
                    if len(seen) > ALIGN_MAX_PAGES:
                        occ[pr] = None
                        need.discard(pr)

    cands = []
    for i, prs in probes.items():
        if any(pr in occ and occ[pr] is None for pr in prs):
            continue
        hit: dict[int, list[int]] = {}
        for pr in prs:
            for x in occ.get(pr) or ():
                h = hit.setdefault(bisect.bisect_right(starts, x) - 1, [x, 0])
                h[0], h[1] = min(h[0], x), h[1] + 1
        if hit and len(hit) <= ALIGN_MAX_PAGES:
            cands.append((i, [(x, q, len(norms[i]) * c * 3 // len(prs)) for q, (x, c) in sorted(hit.items())]))

    pos = sorted({x for _, cs in cands for x, _, _ in cs})
    rank = {x: k + 1 for k, x in enumerate(pos)}
    tree: list[tuple[tuple[int, int], int]] = [((0, 0), -1)] * (len(pos) + 1)
    nodes: list[tuple[int, int, int]] = []

    def best(k: int) -> tuple[tuple[int, int], int]:
        r = ((0, 0), -1)
        while k > 0:
            r, k = max(r, tree[k]), k - (k & -k)
        return r

    def raise_(k: int, v: tuple[tuple[int, int], int]) -> None:
        while k <= len(pos):
            tree[k], k = max(tree[k], v), k + (k & -k)

    for i, cs in cands:
        ups = []
        for x, q, w in cs:
            score, prev = best(rank[x] - 1)
            nodes.append((i, q, prev))
            ups.append((rank[x], ((score[0] + w, score[1] - q), len(nodes) - 1)))
        for k, v in ups:
            raise_(k, v)

    chain: dict[int, int] = {}
    k = best(len(pos))[1]
    while k >= 0:
        i, q, k = nodes[k]
        chain[i] = q

    page_of: list[int] = []
    titles: list[tuple[int, str]] = []
    pending: list[int] = []
    p, ok, total = 0, 0, 0
    for i, (line, n) in enumerate(zip(lines, norms)):
        if len(n) < 4:
            pending.append(i)
            page_of.append(p)
            continue
        total += len(n)
        if i in chain:
            p = chain[i]
            ok += len(n)
        for pk in pending:
            page_of[pk] = p
        pending = []
        page_of.append(p)
        if line.lstrip().startswith("#") and len(n) <= TITLE_MAX:
            titles.append((p, n))
    log.info("쪽 맞춤: 줄 글자 %.1f%% 를 쪽 글(rhwp·PDF)에서 찾음", 100 * ok / max(1, total))
    return page_of, titles


def is_title(text: str, titles: list[str]) -> bool:
    n = norm(text)
    return len(n) >= 2 and any(n == t or (len(n) >= 4 and n in t) for t in titles)
