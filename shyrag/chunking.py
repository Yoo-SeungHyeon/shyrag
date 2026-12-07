from __future__ import annotations

import bisect
import hashlib
import re
from typing import Sequence

from shyrag.errors import ChunkError
from shyrag.types import Chunk, Page, ParsedDocument, Sheet

TARGET = 1500
MAX = 6000
SHORT = 200
SPLIT_LEVEL = 2
SHEET_HEAD_ROWS = 5
PROBE = 15

HEADING = re.compile(r"^(#{1,6})\s+(.*?)\s*#*\s*$")
LETTER = re.compile(r"[가-힣A-Za-z]")
CAPTION = re.compile(r"^<\s*(표|그림|사진|도)\s*[\d.\-\s]+>")
SENTENCE_SPLIT = re.compile(r"(?<=[.!?。])\s+")
SPACE_SPLIT = re.compile(r"(?<=\s)")
PIPE_SEP = re.compile(r"^\s*\|?(\s*:?-{3,}:?\s*\|)+\s*:?-*:?\s*$")
TAG = re.compile(r"""(</?[A-Za-z](?:[^>"'\n]+|"[^"\n]*"|'[^'\n]*'|["'])*+>)""")
SEP_LINE = re.compile(r"^[ \t]*\|?[ \t:|-]*-[ \t:|-]*$", re.M)
KEEP = re.compile(r"[0-9A-Za-z가-힣]+")
TABLE_OPEN = re.compile(r"<table(?=[\s>]|$)", re.I)
TABLE_CLOSE = re.compile(r"</table\s*>", re.I)


def chunk(
    source: ParsedDocument | Sequence[Page] | Sequence[Sheet] | str,
    *,
    target_chars: int = TARGET,
    max_chars: int = MAX,
    short_chars: int = SHORT,
    split_level: int = SPLIT_LEVEL,
    sheet_head_rows: int = SHEET_HEAD_ROWS,
) -> list[Chunk]:
    if target_chars <= 0 or max_chars <= 0 or target_chars > max_chars:
        raise ChunkError(f"유효하지 않은 청크 크기 설정입니다: target={target_chars}, max={max_chars}")

    if isinstance(source, str):
        if not source.strip():
            return []
        raw_chunks = _chunk_pages(
            [Page(page=1, markdown=source, boxes=[])],
            target_chars=target_chars,
            max_chars=max_chars,
            short_chars=short_chars,
            split_level=split_level,
        )
    elif isinstance(source, ParsedDocument):
        if source.pages:
            raw_chunks = _chunk_pages(
                source.pages,
                target_chars=target_chars,
                max_chars=max_chars,
                short_chars=short_chars,
                split_level=split_level,
            )
        elif source.sheets:
            raw_chunks = [_sheet_summary(s, max_chars=max_chars, head_rows=sheet_head_rows) for s in source.sheets]
        else:
            return []
    else:
        items = list(source)
        if not items:
            return []
        if isinstance(items[0], Page):
            raw_chunks = _chunk_pages(
                items,
                target_chars=target_chars,
                max_chars=max_chars,
                short_chars=short_chars,
                split_level=split_level,
            )
        elif isinstance(items[0], Sheet):
            raw_chunks = [_sheet_summary(s, max_chars=max_chars, head_rows=sheet_head_rows) for s in items]
        else:
            raise ChunkError(f"지원하지 않는 입력 타입입니다: {type(items[0]).__name__}")

    out: list[Chunk] = []
    for i, c in enumerate(raw_chunks, start=1):
        text = c["text"]
        out.append(
            Chunk(
                chunk_no=i,
                kind=c["kind"],
                text=text,
                text_hash=hashlib.sha256(text.encode("utf-8")).hexdigest(),
                page_start=c["page_start"],
                page_end=c["page_end"],
                box_start=c["box_start"],
                box_end=c["box_end"],
                toc_path=list(c["toc_path"]),
            )
        )
    return out


def _chunk_pages(
    pages: Sequence[Page],
    *,
    target_chars: int,
    max_chars: int,
    short_chars: int,
    split_level: int,
) -> list[dict]:
    blocks = _join_tables([b for p in pages for b in _page_blocks(p.page, p.markdown)])
    toc: list[tuple[int, str]] = []
    pieces = []
    for sec in _sections(blocks, short_chars=short_chars, split_level=split_level):
        for piece in _pack(
            _units(sec, target_chars=target_chars, max_chars=max_chars),
            target_chars=target_chars,
            max_chars=max_chars,
            short_chars=short_chars,
        ):
            text = "\n\n".join(u[1] for u in piece)
            pieces.append(
                (
                    text,
                    "\n\n".join(u[2] for u in piece),
                    _toc_path(toc, text.split("\n")),
                    *(u[k] if not _plain(u[2]) else None for u, k in ((piece[0], 3), (piece[-1], 4))),
                )
            )

    full, starts = "", []
    for p in pages:
        starts.append(len(full))
        full += _plain(p.markdown)
    page_nos = [p.page for p in pages]
    joined = "".join(_plain(x[1]) for x in pieces)
    if joined != full:
        at = next((i for i, (a, b) in enumerate(zip(joined, full)) if a != b), min(len(joined), len(full)))
        where = page_nos[bisect.bisect_right(starts, min(at, len(full) - 1)) - 1] if full else "-"
        raise ChunkError(f"내용 보존 실패: 청크 글과 쪽 글이 {where}쪽에서 다릅니다")
    for i, (text, *_) in enumerate(pieces, start=1):
        if len(text) > max_chars:
            raise ChunkError(f"{i}번 청크가 {len(text)}자로 최대 {max_chars}자를 넘습니다 (자를 수 없는 긴 HTML 태그 등)")

    page_boxes = _page_boxes(pages)
    cursor: dict[int, int] = {}
    chunks, off = [], 0
    for text, orig, path, p_first, p_last in pieces:
        n = len(_plain(orig))
        if full:
            a, b = min(off, len(full) - 1), min(off + max(n, 1) - 1, len(full) - 1)
            ia, ib = bisect.bisect_right(starts, a) - 1, bisect.bisect_right(starts, b) - 1
            ps, pe = p_first or page_nos[ia], p_last or page_nos[ib]
            head = full[a : (starts[ia + 1] if ia + 1 < len(starts) else len(full))][: b - a + 1]
            tail = full[max(a, starts[ib]) : b + 1]
        else:
            ps, pe = p_first or page_nos[0], p_last or page_nos[-1]
            head = tail = ""
        box_start, box_end = _locate(page_boxes.get(ps), page_boxes.get(pe), head, tail, cursor, ps, pe)
        chunks.append(
            {
                "kind": "body",
                "page_start": ps,
                "page_end": pe,
                "box_start": box_start,
                "box_end": box_end,
                "toc_path": path,
                "text": text,
            }
        )
        off += n
    return chunks


def _page_blocks(page: int, md: str) -> list[dict]:
    out: list[dict] = []
    cur: list[str] = []
    kind: str | None = None
    depth = 0

    def close() -> None:
        nonlocal cur, kind
        if cur:
            out.append(
                {
                    "kind": kind,
                    "lines": cur,
                    "p0": page,
                    "p1": page,
                    "html": kind == "table" and bool(TABLE_OPEN.match(cur[0].lstrip())),
                }
            )
        cur, kind = [], None

    for line in md.replace("\r\n", "\n").replace("\r", "\n").split("\n"):
        s = line.strip()
        d = len(TABLE_OPEN.findall(s)) - len(TABLE_CLOSE.findall(s))
        if depth > 0:
            cur.append(line)
            depth += d
            if depth <= 0:
                close()
        elif TABLE_OPEN.match(s):
            close()
            kind, cur = "table", [line]
            depth = d
            if depth <= 0:
                close()
        elif s.startswith("|"):
            if kind != "table":
                close()
            kind = "table"
            cur.append(line)
        elif _heading(s):
            close()
            kind, cur = "heading", [line]
            close()
        elif not s:
            close()
        else:
            if kind != "text":
                close()
            kind = "text"
            cur.append(line)
    close()
    for i, b in enumerate(out):
        b["first"], b["last"] = i == 0, i == len(out) - 1
    return out


def _join_tables(blocks: list[dict]) -> list[dict]:
    out: list[dict] = []
    for b in blocks:
        prev = out[-1] if out else None
        if (
            prev
            and prev["kind"] == b["kind"] == "table"
            and prev["last"]
            and b["first"]
            and b["p0"] == prev["p1"] + 1
            and prev["html"] == b["html"]
            and _cols(prev) == _cols(b)
        ):
            if b["html"]:
                t1 = re.sub(r"</table\s*>\s*$", "", "\n".join(prev["lines"]), flags=re.I)
                t2 = re.sub(r"^\s*<table[^>]*>", "", "\n".join(b["lines"]), flags=re.I)
                prev["lines"] = (t1 + "\n" + t2).split("\n")
            else:
                rest = b["lines"][:1] + b["lines"][2:] if len(b["lines"]) > 1 and PIPE_SEP.match(b["lines"][1]) else b["lines"]
                prev["lines"] = prev["lines"] + rest
            prev["p1"], prev["last"] = b["p1"], b["last"]
        else:
            out.append(b)
    return out


def _cols(b: dict) -> int:
    if not b["html"]:
        return len(b["lines"][0].strip().strip("|").split("|"))
    rows = re.split(r"<tr[\s>]", "\n".join(b["lines"]), flags=re.I)[1:]
    return max(
        (sum(int(m or 1) for m in re.findall(r'<t[dh](?:[^>]*?colspan="?(\d+))?[^>]*>', r, flags=re.I)) for r in rows),
        default=0,
    )


def _sections(blocks: list[dict], *, short_chars: int, split_level: int) -> list[list[dict]]:
    secs: list[list[dict]] = [[]]
    for b in blocks:
        h = _heading(b["lines"][0].strip()) if b["kind"] == "heading" else None
        if h and h[0] <= split_level and secs[-1]:
            secs.append([])
        secs[-1].append(b)
    size = lambda sec: sum(len("\n".join(b["lines"])) for b in sec)
    merged: list[list[dict]] = []
    pending: list[dict] = []
    for sec in secs:
        pending += sec
        if size(pending) >= short_chars:
            merged.append(pending)
            pending = []
    if pending:
        if merged:
            merged[-1] += pending
        else:
            merged.append(pending)
    return merged


def _units(sec: list[dict], *, target_chars: int, max_chars: int) -> list[tuple]:
    blocks = [[b["kind"], list(b["lines"]), b.get("html"), b["p0"], b["p1"]] for b in sec]
    for i, (k, lines, *_) in enumerate(blocks):
        if k != "table":
            continue
        before = blocks[i - 1] if i > 0 else None
        if before and before[0] != "table" and before[1] and _is_caption_before(before[1][-1]):
            lines.insert(0, before[1].pop())
        after = blocks[i + 1] if i + 1 < len(blocks) else None
        if after and after[0] != "table" and after[1] and _is_caption(after[1][0]):
            lines.append(after[1].pop(0))
    units = []
    for k, lines, html, p0, p1 in blocks:
        if not lines:
            continue
        if k == "table":
            joined = "\n".join(lines)
            units += (
                [("table", joined, joined, p0, p1)]
                if len(joined) <= max_chars
                else [("table", t, o, p0, p1) for t, o in _split_table(lines, html, target_chars=target_chars, max_chars=max_chars)]
            )
        else:
            units += [("text", p, p, p0, p1) for p in _paras(lines, target_chars=target_chars)]
    return units


def _pack(units: list[tuple], *, target_chars: int, max_chars: int, short_chars: int) -> list[list[tuple]]:
    size = lambda p: sum(len(u[1]) for u in p) + 2 * (len(p) - 1)
    pieces: list[list[tuple]] = []
    for u in units:
        if pieces and size(pieces[-1]) + 2 + len(u[1]) <= target_chars:
            pieces[-1].append(u)
        else:
            pieces.append([u])
    i = 0
    while len(pieces) > 1 and i < len(pieces):
        if size(pieces[i]) >= short_chars:
            i += 1
        elif i > 0 and size(pieces[i - 1]) + 2 + size(pieces[i]) <= max_chars:
            pieces[i - 1].extend(pieces.pop(i))
        elif i + 1 < len(pieces) and size(pieces[i]) + 2 + size(pieces[i + 1]) <= max_chars:
            short = pieces.pop(i)
            pieces[i][:0] = short
        else:
            i += 1
    return pieces


def _split_table(lines: list[str], html: bool, *, target_chars: int, max_chars: int) -> list[tuple[str, str]]:
    text = "\n".join(lines)
    prefix = suffix = tail = ""
    rows, header = lines, []
    m = re.search(r"<tr[\s>]", text, flags=re.I) if html else None
    if m:
        ends = [e for e in re.finditer(r"</table\s*>", text, flags=re.I) if e.start() > m.start()]
        e0, e1 = (ends[-1].start(), ends[-1].end()) if ends else (len(text), len(text))
        prefix, suffix, tail = text[: m.start()].rstrip("\n"), text[e0:e1], text[e1:].strip("\n")
        rows = [r for r in re.split(r"\n?(?=<tr[\s>])", text[m.start() : e0], flags=re.I) if r]
        header = rows[:1] if rows and "<th" in rows[0].lower() else []
    elif not html:
        sep = next((i for i, ln in enumerate(lines[:4]) if PIPE_SEP.match(ln)), None)
        header = lines[: sep + 1] if sep is not None else []
    rows = rows[len(header) :]
    fixed = len(suffix) + 2
    room = max_chars - fixed - len(prefix) - (len("\n".join(header)) + 1 if header else 0)
    need = max([max_chars // 3] + [len(t) for r in rows for t in TAG.findall(r)])
    if room < need:
        rows, header, room = header + rows, [], max_chars - fixed - len(prefix)
    if room < need:
        o = re.search(r"<table(?:\s[^>]*)?>", prefix, flags=re.I)
        keep = o.group() if o else ""
        rows, prefix = [x for x in [prefix.replace(keep, "", 1).strip("\n")] if x] + rows, keep
        room = max_chars - fixed - len(prefix)
    bodies: list[list[str]] = []
    body: list[str] = []
    for r in rows:
        for p in [r] if len(r) <= room else _hard_split(r, room):
            if body and len("\n".join(body)) + 1 + len(p) > room:
                bodies.append(body)
                body = []
            body.append(p)
    if body or not bodies:
        bodies.append(body)
    out = []
    for i, b in enumerate(bodies):
        t = "\n".join(x for x in [prefix, *header, *b, suffix] if x)
        out.append((t, t if i == 0 else "\n".join(b)))
    if tail and len(out[-1][0]) + 1 + len(tail) <= max_chars:
        out[-1] = (out[-1][0] + "\n" + tail, out[-1][1] + "\n" + tail)
    elif tail:
        out += [(p, p) for p in _paras(tail.split("\n"), target_chars=target_chars)]
    return out


def _paras(lines: list[str], *, target_chars: int) -> list[str]:
    return _pack_lines([q for ln in lines for q in _hard_split(ln, target_chars)], target_chars, "\n")


def _pack_lines(items: list[str], limit: int, joiner: str) -> list[str]:
    out: list[str] = []
    for it in items:
        if out and len(out[-1]) + len(joiner) + len(it) <= limit:
            out[-1] += joiner + it
        else:
            out.append(it)
    return out


def _hard_split(s: str, limit: int) -> list[str]:
    if limit <= 0:
        raise ChunkError(f"자를 길이가 {limit}자입니다 (머리가 너무 긴 표)")
    if len(s) <= limit:
        return [s]
    for sep in (SENTENCE_SPLIT, SPACE_SPLIT):
        parts, cur = [], ""
        for i, seg in enumerate(TAG.split(s)):
            subs = [seg] if i % 2 else sep.split(seg)
            cur += subs[0]
            for x in subs[1:]:
                parts.append(cur)
                cur = x
        parts = [p for p in parts + [cur] if p]
        if len(parts) > 1:
            return _pack_lines([q for p in parts for q in _hard_split(p, limit)], limit, " " if sep is SENTENCE_SPLIT else "")
    out = []
    while len(s) > limit:
        tag = next((t for t in TAG.finditer(s) if t.end() > limit), None)
        cut = (tag.start() or tag.end()) if tag and tag.start() < limit else limit
        out.append(s[:cut])
        s = s[cut:]
    return out + [s] if s else out


def _heading(line: str) -> tuple[int, str] | None:
    m = HEADING.match(line)
    if not m or not LETTER.search(m.group(2)):
        return None
    return len(m.group(1)), m.group(2)


def _is_caption(line: str) -> bool:
    return bool(CAPTION.match(line.strip().lstrip("*_ ")))


def _is_caption_before(line: str) -> bool:
    return _is_caption(line) or _heading(line.strip()) is not None


def _toc_path(toc: list[tuple[int, str]], lines: list[str]) -> list[str]:
    def feed(ls: list[str]) -> None:
        for ln in ls:
            h = _heading(ln.strip())
            if h:
                while toc and toc[-1][0] >= h[0]:
                    toc.pop()
                toc.append(h)

    k = 0
    while k < len(lines) and (not lines[k].strip() or _heading(lines[k].strip())):
        k += 1
    feed(lines[:k])
    path = [t for _, t in toc]
    feed(lines[k:])
    return path


def _plain(s: str) -> str:
    return re.sub(r"\s+", "", SEP_LINE.sub("", TAG.sub("", s)))


def _norm(s: str) -> str:
    return "".join(KEEP.findall(TAG.sub(" ", s))).lower()


def _page_boxes(pages: Sequence[Page]) -> dict[int, tuple[str, list[int], int, int]]:
    out: dict[int, list] = {}
    for p in pages:
        for b in p.boxes:
            e = out.setdefault(p.page, ["", [], b.box_no, b.box_no])
            e[3] = b.box_no
            if b.block_kind in ("header", "footer"):
                continue
            n = _norm(b.text)
            e[0] += n
            e[1] += [b.box_no] * len(n)
    return {p: tuple(e) for p, e in out.items()}


def _locate(bs, be, head: str, tail: str, cursor: dict[int, int], ps: int, pe: int) -> tuple[int | None, int | None]:
    h, t = _norm(head), _norm(tail)
    lo = cursor.get(ps, 0)
    s_text, s_own, s_first, _ = bs or ("", [], None, None)
    e_text, e_own, _, e_last = be or ("", [], None, None)
    s_pos = _find(s_text, [h[i : i + PROBE] for i in range(0, min(len(h), PROBE * 10), PROBE)], lo)
    start = s_own[s_pos[0]] if s_pos else s_own[lo] if lo < len(s_own) else s_first
    e_lo = (s_pos[0] if s_pos else lo) if ps == pe else cursor.get(pe, 0)
    e_pos = _find(e_text, [t[max(0, len(t) - i - PROBE) : len(t) - i] for i in range(0, min(len(t), PROBE * 10), PROBE)], e_lo)
    end = e_last
    if e_pos:
        end, cursor[pe] = e_own[sum(e_pos) - 1], sum(e_pos)
    if ps == pe and end is not None and start is not None and end < start:
        end = start
    return start, end


def _find(text: str, probes: list[str], lo: int) -> tuple[int, int] | None:
    for w in probes:
        if len(w) < 2:
            return None
        pos = text.find(w, lo)
        pos = pos if pos >= 0 else text.find(w)
        if pos >= 0:
            return pos, len(w)
    return None


def _sheet_summary(sheet: Sheet, *, max_chars: int, head_rows: int) -> dict:
    cols = []
    for c in sheet.columns:
        extra = ", ".join(str(x) for x in (c.type, c.unit) if x)
        cols.append(f"{c.name}({extra})" if extra else c.name)
    text = f"시트: {sheet.name}\n열 {len(cols)}개: {', '.join(cols)}\n행 {sheet.row_count}개"
    text = text[:max_chars]
    rows = [r.text for r in sheet.rows[:head_rows]]
    if rows and len(text) < max_chars:
        text += f", 앞 {len(rows)}행:"
        for r in rows:
            if len(text) + 1 + len(r) > max_chars:
                break
            text += "\n" + r
    return {
        "kind": "sheet_summary",
        "page_start": None,
        "page_end": None,
        "box_start": None,
        "box_end": None,
        "toc_path": [sheet.name],
        "text": text[:max_chars],
    }
