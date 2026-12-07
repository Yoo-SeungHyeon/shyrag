from __future__ import annotations

import logging
import re
import tempfile
import xml.etree.ElementTree as ET
import zipfile
from collections import Counter
from io import BytesIO
from pathlib import Path

from shyrag import _tools_client
from shyrag import pdf as pdf_mod
from shyrag._align import align, build_pages, is_title, norm
from shyrag.config import RagConfig, resolve_config
from shyrag.errors import ParseError
from shyrag.types import ParsedDocument, RenderResult
from shyrag.validate import _check_zip

log = logging.getLogger(__name__)

MC = "{http://schemas.openxmlformats.org/markup-compatibility/2006}"
W = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
NUMBER = re.compile(r"^\s*((?:\d+\.)*\d+\.?|[IVXⅠ-Ⅻ]+\.|[가-힣]\.|\(?\d+\)|[①-⑳])\s+")
LAW_MIN_ARTICLES = 3
ARTICLE = re.compile(r"^(제\s*\d+\s*조(?:\s*의\s*\d+)?)\s*(\([^)]{1,60}\))?\s*(.*)$")
LAW_PART = re.compile(r"^(제\s*\d+\s*[편장](?:\s*의\s*\d+)?)(?:\s+|$)")
LAW_SECTION = re.compile(r"^(제\s*\d+\s*[절관](?:\s*의\s*\d+)?)(?:\s+|$)")
LAW_ANNEX = re.compile(r"^(부\s*칙)(?=\s*(<|$|\())")


def render(
    src: str | Path,
    out_dir: str | Path,
    *,
    config: RagConfig | None = None,
) -> RenderResult:
    cfg = resolve_config(config)
    path = Path(src)
    if not path.is_file():
        raise FileNotFoundError(f"파일이 없습니다: {path}")
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    converted_pdf = _tools_client.word_to_pdf(path, out / "converted.pdf", config=cfg)
    pdf_res = pdf_mod.render(converted_pdf, out, config=cfg)
    return RenderResult(
        format="word",
        pages=pdf_res.pages,
        out_dir=out,
        image_paths=pdf_res.image_paths,
        blank_pages=pdf_res.blank_pages,
        pdf_path=converted_pdf,
        warnings=pdf_res.warnings,
    )


def parse(
    src: str | Path,
    *,
    pdf_path: str | Path | None = None,
    config: RagConfig | None = None,
) -> ParsedDocument:
    cfg = resolve_config(config)
    path = Path(src)
    if not path.is_file():
        raise FileNotFoundError(f"파일이 없습니다: {path}")

    if pdf_path is not None:
        return _parse_with_pdf(path, Path(pdf_path), config=cfg)

    with tempfile.TemporaryDirectory(prefix="rag-word-") as td:
        tmp_pdf = _tools_client.word_to_pdf(path, Path(td) / "converted.pdf", config=cfg)
        return _parse_with_pdf(path, tmp_pdf, config=cfg)


def _parse_with_pdf(src: Path, pdf_file: Path, *, config: RagConfig) -> ParsedDocument:
    if not pdf_file.is_file():
        raise ParseError(f"변환된 PDF가 없습니다: {pdf_file}")

    if src.suffix.lower() == ".docx":
        _check_zip("docx", src, config.unzip_max_mb)
        docx_data = src.read_bytes()
    else:
        docx_data = _tools_client.word_to_docx(src, config=config)
    lines = _markdown_lines(_docx_blocks(docx_data))
    layer = pdf_mod.text_layer(pdf_file, max_pages=config.max_pages)
    plines = [pdf_mod.text_lines([(k, c) for k, c in enumerate(chars) if c], txt) for chars, txt in layer]
    page_of, titles = align(lines, [norm(" ".join(l[0] for l in p)) for p in plines])
    kinds = _running(plines)
    _number_titles(lines, page_of, [[l for l, k in zip(p, ks) if k == "body"] for p, ks in zip(plines, kinds)])

    mds: list[list[str]] = [[] for _ in plines]
    for line, p in zip(lines, page_of):
        mds[p].append(line)

    filled: list[int] = []
    raw_pages: list[tuple[str, list[tuple]]] = []
    for i, p in enumerate(plines):
        body = [l[0] for l, k in zip(p, kinds[i]) if k == "body"]
        if body and not any(norm(x) for x in mds[i]):
            mds[i] = body
            filled.append(i + 1)
        title_left = [t for j, t in titles if j == i]
        table_text = norm(" ".join(x for x in mds[i] if x.lstrip().startswith("|")))
        boxes = []
        for (text, x0, y0, x1, y1, _), kind in zip(p, kinds[i]):
            if kind == "body" and title_left and is_title(NUMBER.sub("", text, 1), title_left):
                kind = "title"
            elif kind == "body" and len(n := norm(text)) >= 2 and n in table_text:
                kind = "table"
            boxes.append((text, x0, y0, x1, y1, kind, "text_layer"))
        raw_pages.append((re.sub(r"\n{3,}", "\n\n", "\n".join(mds[i])).strip("\n"), boxes))

    warnings = (
        [f"docx 글을 맞추지 못한 {len(filled)}쪽은 PDF 줄 글로 채움(표·제목 구조 없음): {', '.join(map(str, filled[:20]))}"]
        if filled
        else []
    )
    pages = build_pages(raw_pages, warnings)
    return ParsedDocument(format="word", pages=pages, warnings=warnings)


def _number_titles(lines: list[str], page_of: list[int], plines: list[list[tuple]]) -> None:
    used: set[tuple[int, int]] = set()
    for k, p in enumerate(page_of):
        if not ((h := re.match(r"(#+) (.+)", lines[k])) and (want := norm(h[2]))):
            continue
        for j, l in enumerate(plines[p]):
            m = NUMBER.match(l[0])
            if (p, j) not in used and want in (norm(l[0]), m and norm(l[0][m.end() :])):
                used.add((p, j))
                if norm(l[0]) != want:
                    lines[k] = f"{h[1]} {m[1]} {lines[k][h.end(1) + 1:]}"
                break


def _docx_blocks(data: bytes) -> list[tuple[str, object]]:
    try:
        with zipfile.ZipFile(BytesIO(data)) as z:
            root = ET.fromstring(z.read("word/document.xml"))
            styles = {}
            try:
                for s in ET.fromstring(z.read("word/styles.xml")).iter(f"{W}style"):
                    name = s.find(f"{W}name")
                    styles[s.get(f"{W}styleId")] = (name.get(f"{W}val") if name is not None else "") or ""
            except (KeyError, ET.ParseError):
                pass
    except (zipfile.BadZipFile, KeyError, ET.ParseError) as e:
        raise ParseError(f"docx 를 읽을 수 없습니다: {e}") from None

    for ac in list(root.iter(f"{MC}AlternateContent")):
        if any((t.text or "").strip() for c in ac.findall(f"{MC}Choice") for t in c.iter(f"{W}t")):
            for c in ac.findall(f"{MC}Fallback"):
                ac.remove(c)

    def ptext(p) -> str:
        out = []
        for el in p.iter():
            if el.tag == f"{W}t":
                out.append(el.text or "")
            elif el.tag == f"{W}tab":
                out.append(" ")
            elif el.tag in (f"{W}br", f"{W}cr"):
                out.append("\n")
        return re.sub(r"[ \t\u00a0]+", " ", "".join(out)).strip()

    def level(p) -> int | None:
        ps = p.find(f"{W}pPr/{W}pStyle")
        name = styles.get(ps.get(f"{W}val"), ps.get(f"{W}val")) if ps is not None else ""
        m = re.search(r"(?:heading|제목)\s*(\d)", name or "", re.I)
        if m:
            return min(6, int(m.group(1)))
        return 1 if (name or "").lower() == "title" else None

    def items(parent):
        for el in parent:
            yield from items(el.findall(f"{W}sdtContent/*")) if el.tag == f"{W}sdt" else [el]

    blocks = []
    for el in items(root.findall(f"{W}body/*")):
        if el.tag == f"{W}p":
            t = ptext(el)
            if t:
                lv = level(el)
                blocks.append(("h", (lv, t)) if lv else ("p", t))
        elif el.tag == f"{W}tbl":
            rows = []
            for tr in el.findall(f"{W}tr"):
                row = []
                for tc in tr.findall(f"{W}tc"):
                    pr = tc.find(f"{W}tcPr")
                    span = pr.find(f"{W}gridSpan") if pr is not None else None
                    vm = pr.find(f"{W}vMerge") if pr is not None else None
                    cont = vm is not None and vm.get(f"{W}val") in (None, "continue")
                    txt = "" if cont else " ".join(t for p in tc.iter(f"{W}p") if (t := ptext(p)))
                    row += [txt] + [""] * (int(span.get(f"{W}val")) - 1 if span is not None else 0)
                rows.append(row)
            if rows:
                blocks.append(("table", rows))
    return blocks


def _markdown_lines(blocks: list[tuple[str, object]]) -> list[str]:
    law = sum(1 for k, v in blocks if k == "p" and (h := _law_heading(v)) and h[0] == 4) >= LAW_MIN_ARTICLES
    out, first = [], True
    for kind, val in blocks:
        if kind == "table":
            md = pdf_mod.matrix_to_md(val)
            if md:
                out += ["", *md.split("\n"), ""]
            continue
        if kind == "h":
            out += ["", f"{'#' * val[0]} {val[1]}", ""]
            first = False
            continue
        h = _law_heading(val) if law else None
        if law and first and not h:
            out += [f"# {val}", ""]
        elif h:
            out += ["", f"{'#' * h[0]} {h[1]}", ""] + ([h[2], ""] if h[2] else [])
        elif not law and (lv := pdf_mod.heading_level(val)):
            out += ["", f"{'#' * lv} {val}", ""]
        else:
            out += [*val.split("\n"), ""]
        first = False
    return out


def _law_heading(t: str) -> tuple[int, str, str] | None:
    s = t.strip()
    m = ARTICLE.match(s)
    if m and (m.group(2) or not m.group(3) or m.group(3).startswith(("삭제", "<", "["))):
        return 4, re.sub(r"\s+", "", m.group(1)) + (m.group(2) or ""), (m.group(3) or "").strip()
    if LAW_ANNEX.match(s):
        return 2, s, ""
    if (LAW_PART.match(s) or LAW_SECTION.match(s)) and len(s) <= 60:
        return (2 if LAW_PART.match(s) else 3), s, ""
    return None


def _running(pages: list[list[tuple]]) -> list[list[str]]:
    key = lambda s: re.sub(r"[^가-힣A-Za-z]", "", s).lower()
    edge = lambda l: (l[2] + l[4]) / 2 < pdf_mod.EDGE or (l[2] + l[4]) / 2 > 1 - pdf_mod.EDGE
    freq = Counter(k for p in pages for k in {key(l[0]) for l in p if edge(l)})
    many = max(2, 0.3 * len(pages))
    run = lambda l: edge(l) and (not key(l[0]) or freq[key(l[0])] >= many)
    return [[("header" if l[2] < 0.5 else "footer") if run(l) else "body" for l in p] for p in pages]
