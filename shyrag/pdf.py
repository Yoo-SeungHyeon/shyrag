from __future__ import annotations

import base64
import json
import logging
import os
import re
import tempfile
import threading
import urllib.request
from collections import Counter
from html.parser import HTMLParser
from io import BytesIO
from pathlib import Path
from typing import Literal

import pypdfium2 as pdfium
import pypdfium2.raw as R
from PIL import Image

from shyrag._align import build_pages, is_blank_png, page_list
from shyrag.config import RagConfig, resolve_config
from shyrag.errors import ParseError, RenderError
from shyrag.types import ParsedDocument, RenderResult

log = logging.getLogger(__name__)
_PDFIUM_LOCK = threading.Lock()

WIDTH = 1664
MODEL = "nemotron-parse"
PROMPT = "</s><s><predict_bbox><predict_classes><output_markdown><predict_text_in_pic>"
MAX_TOKENS = 8744
OCR_GIVE_UP = 3
BLANK_INK = 0.0005
TABLE_PAD = 0.01
TABLE_KEEP = 0.9
SPLIT_OVERLAP = 0.05
SPLIT_DEPTH = 2
SPLIT_MIN_PX = 64
PAD = 0.004
MIN_TL = 3
LOW_SIM = 0.30
EDGE = 0.08

MEANINGFUL = re.compile(r"[가-힣A-Za-z0-9]")
BLOCK_RX = re.compile(r"<x_([\d.]+)><y_([\d.]+)>(.*?)<x_([\d.]+)><y_([\d.]+)><class_([^>]+)>", re.S)
KIND = {
    "Title": "title",
    "Section-header": "title",
    "Table": "table",
    "Picture": "picture",
    "Chart": "picture",
    "Caption": "caption",
    "Page-header": "header",
    "Page-footer": "footer",
}
HEADER_CLASSES = {"Section-header": 3, "Title": 1}

LEVELS = [
    (1, re.compile(r"^(제\s*\d+\s*[장편부]|(?:[IVX]{1,4}|[Ⅰ-Ⅻ])\s*\.|(?:[IVX]{1,4}|[Ⅰ-Ⅻ])\s+[가-힣]|PART\s*\d)")),
    (2, re.compile(r"^(\d+\s*\.\s*\d+(?!\s*\.\s*\d)\s|\d+\s*\.\s+\S|제\s*\d+\s*절)")),
    (3, re.compile(r"^(\d+\.\d+\.\d+|[가-하]\s*\.\s|□|■)")),
]
CAPTION = re.compile(r"^<\s*(표|그림|사진|도)\s*[\d.\-\s]+>")
NOT_HEADING = [
    re.compile(r"^\d{4}\s*\.\s*\d{1,2}\s*\.?(\s*\d{1,2}\s*\.?)?$"),
    re.compile(r"\S\s+\d{1,3}$"),
]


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

    image_paths: list[Path] = []
    with tempfile.TemporaryDirectory(prefix=".pdf-stage-", dir=out) as stage_str:
        stage = Path(stage_str)
        with _PDFIUM_LOCK:
            try:
                pdf = pdfium.PdfDocument(path)
            except Exception as e:
                raise RenderError(f"PDF를 열 수 없습니다: {e}") from e
            try:
                n = len(pdf)
                if n > cfg.max_pages:
                    raise RenderError(f"쪽 수 {n:,}쪽이 상한 {cfg.max_pages:,}쪽을 넘습니다")
                sizes = [pdf.get_page_size(i) for i in range(n)]
                for i, (w, h) in enumerate(sizes, start=1):
                    if (px := round(h * WIDTH / w)) > cfg.page_max_height:
                        raise RenderError(f"{i}쪽 그림 세로가 {px:,}px 로 상한 {cfg.page_max_height:,}px 을 넘습니다")
                for i, (page, (w, _)) in enumerate(zip(pdf, sizes), start=1):
                    page.render(scale=WIDTH / w).to_pil().save(stage / f"{i:04d}.png")
                    page.close()
            finally:
                pdf.close()

        staged = sorted((p for p in stage.glob("*.png") if p.stem.isdigit()), key=lambda p: int(p.stem))
        if len(staged) != n:
            raise RenderError(f"쪽 수가 맞지 않습니다: 원본 {n}쪽, 그림 {len(staged)}장")

        for old_png in out.glob("*.png"):
            if old_png.stem.isdigit():
                old_png.unlink(missing_ok=True)
        for src_png in staged:
            dst_png = out / src_png.name
            os.replace(src_png, dst_png)
            image_paths.append(dst_png)

    blank = [i for i, p in enumerate(image_paths, start=1) if is_blank_png(p)]
    warnings = [f"렌더링: 빈 쪽 {page_list(blank)}"] if blank else []
    return RenderResult(
        format="pdf",
        pages=n,
        out_dir=out,
        image_paths=image_paths,
        blank_pages=blank,
        warnings=warnings,
    )


def parse(
    src: str | Path,
    *,
    mode: Literal["text", "ocr", "hybrid"] = "hybrid",
    images_dir: str | Path | None = None,
    config: RagConfig | None = None,
    ocr_url: str | None = None,
) -> ParsedDocument:
    if mode not in ("text", "ocr", "hybrid"):
        raise ValueError(f"mode 는 'text', 'ocr', 'hybrid' 중 하나입니다 (받은 값: {mode!r})")
    cfg = resolve_config(config)
    endpoint = (ocr_url or cfg.ocr_url).rstrip("/")
    path = Path(src)
    if not path.is_file():
        raise FileNotFoundError(f"파일이 없습니다: {path}")

    if mode == "text":
        layer = text_layer(path, max_pages=cfg.max_pages)
        raw = [_merge([], chars, txt) for chars, txt in layer]
        _mark_running(raw)
        warnings: list[str] = []
        pages = build_pages([_page_out(units) for units in raw], warnings)
        return ParsedDocument(format="pdf", pages=pages, warnings=warnings)

    if images_dir is not None:
        return _parse_with_images(
            path, Path(images_dir), mode=mode, ocr_url=endpoint, timeout=cfg.ocr_timeout, max_pages=cfg.max_pages
        )

    with tempfile.TemporaryDirectory(prefix="rag-pdf-") as td:
        r = render(path, td, config=cfg)
        doc = _parse_with_images(
            path, r.out_dir, mode=mode, ocr_url=endpoint, timeout=cfg.ocr_timeout, max_pages=cfg.max_pages
        )
        return doc


def _parse_with_images(
    src: Path,
    png_dir: Path,
    *,
    mode: Literal["ocr", "hybrid"],
    ocr_url: str,
    timeout: int,
    max_pages: int | None = None,
) -> ParsedDocument:
    layer = text_layer(src, max_pages=max_pages) if mode == "hybrid" else _empty_layer(src, max_pages=max_pages)
    raw = []
    failed: list[int] = []
    review: list[int] = []
    down = 0

    for no, (chars, txt) in enumerate(layer, start=1):
        blocks: list[dict] = []
        problem: str | None = None
        try:
            with Image.open(png_dir / f"{no:04d}.png") as opened:
                im = opened.convert("RGB")
            if not _blank(im):
                if down >= OCR_GIVE_UP:
                    failed.append(no)
                else:
                    blocks, problem = _ocr_page(im, ocr_url=ocr_url, timeout=timeout)
                    down = 0
        except Exception as e:
            log.warning("%s %d쪽 OCR 실패: %s", src.name, no, e)
            failed.append(no)
            down += isinstance(e, ConnectionError)
        if problem:
            review.append(no)
        raw.append(_merge(blocks, chars, txt))

    if mode == "hybrid":
        _mark_running(raw)

    warnings: list[str] = []
    if failed:
        if mode == "hybrid":
            warnings.append(f"OCR 실패 {len(failed)}쪽은 텍스트 레이어만 씀(그림 속 글 없음): {_pages(failed)}")
        else:
            warnings.append(f"OCR 실패 {len(failed)}쪽(빈 결과): {_pages(failed)}")
    if review:
        warnings.append(f"OCR 출력이 잘리거나 반복된 쪽 {len(review)}개(검수 필요): {_pages(review)}")

    pages = build_pages([_page_out(units) for units in raw], warnings)
    return ParsedDocument(format="pdf", pages=pages, warnings=warnings)


def _empty_layer(src: Path, *, max_pages: int | None = None) -> list[tuple[list, str]]:
    with _PDFIUM_LOCK:
        try:
            pdf = pdfium.PdfDocument(src)
        except Exception as e:
            raise ParseError(f"PDF를 열 수 없습니다: {e}") from e
        try:
            n = len(pdf)
            if max_pages is not None and n > max_pages:
                raise ParseError(f"쪽 수 {n:,}쪽이 상한 {max_pages:,}쪽을 넘습니다")
            return [([], "") for _ in range(n)]
        finally:
            pdf.close()


def _pages(nos: list[int]) -> str:
    return ", ".join(map(str, nos[:20])) + (" …" if len(nos) > 20 else "")


def text_layer(src: Path, *, max_pages: int | None = None) -> list[tuple[list, str]]:
    with _PDFIUM_LOCK:
        try:
            pdf = pdfium.PdfDocument(src)
        except Exception as e:
            raise ParseError(f"PDF를 열 수 없습니다: {e}") from e
        out = []
        try:
            n = len(pdf)
            if max_pages is not None and n > max_pages:
                raise ParseError(f"쪽 수 {n:,}쪽이 상한 {max_pages:,}쪽을 넘습니다")
            for page in pdf:
                tp = page.get_textpage()
                l, b, r, t = page.get_cropbox()
                rot = page.get_rotation() % 360
                w, h = (r - l, t - b) if rot % 180 == 0 else (t - b, r - l)
                disp = {
                    0: lambda x, y: (x - l, t - y),
                    90: lambda x, y: (y - b, x - l),
                    180: lambda x, y: (r - x, y - b),
                    270: lambda x, y: (t - y, r - x),
                }[rot]
                chars, txt = [], []
                for i in range(tp.count_chars()):
                    ch = chr(R.FPDFText_GetUnicode(tp.raw, i) or 32)
                    txt.append(ch)
                    if ch.isspace() or ch in "\ufffe\uffff":
                        chars.append(None)
                        continue
                    cl, cb, cr, ct = tp.get_charbox(i)
                    (ax, ay), (bx, by) = disp(cl, cb), disp(cr, ct)
                    clamp = lambda v, d: min(1.0, max(0.0, v / d)) if d else 0.0
                    chars.append((ch, clamp(min(ax, bx), w), clamp(min(ay, by), h), clamp(max(ax, bx), w), clamp(max(ay, by), h)))
                out.append((chars, "".join(txt)))
                tp.close()
                page.close()
        finally:
            pdf.close()
    return out


def text_lines(items: list[tuple[int, tuple]], txt: str) -> list[tuple]:
    rows = []
    for k, c in sorted(items, key=lambda kc: ((kc[1][2] + kc[1][4]) / 2, kc[1][1])):
        cy, hh = (c[2] + c[4]) / 2, c[4] - c[2]
        if rows and abs(cy - rows[-1]["cy"]) <= 0.5 * max(hh, rows[-1]["h"]):
            L = rows[-1]
            L["cs"].append((k, c))
            L["cy"] += (cy - L["cy"]) / len(L["cs"])
            L["h"] = max(L["h"], hh)
            continue
        rows.append({"cy": cy, "h": hh, "cs": [(k, c)]})
    out = []
    for no, L in enumerate(sorted(rows, key=lambda L: L["cy"])):
        seg, prev = [], None
        for k, c in sorted(L["cs"], key=lambda kc: kc[1][1]):
            if prev is not None:
                pk, pc = prev
                gap = c[1] - pc[3]
                if gap > 2 * L["h"]:
                    out.append(_line(seg, no))
                    seg = []
                else:
                    lo, hi = sorted((pk, k))
                    between = txt[lo + 1 : hi]
                    if between and not between.strip():
                        sp = " " in between or "\t" in between or gap > 0.5 * L["h"]
                    else:
                        sp = hi - lo != 1 and gap > 0.5 * L["h"]
                    if sp:
                        seg.append((" ", None))
            seg.append((c[0], c))
            prev = (k, c)
        out.append(_line(seg, no))
    return out


def _line(seg: list, no: int) -> tuple:
    cs = [c for _, c in seg if c]
    return (
        "".join(ch for ch, _ in seg),
        min(c[1] for c in cs),
        min(c[2] for c in cs),
        max(c[3] for c in cs),
        max(c[4] for c in cs),
        no,
    )


def text_rows(lines: list[tuple]) -> list[tuple[str, list[tuple]]]:
    rows: dict[int, list[tuple]] = {}
    for ln in lines:
        rows.setdefault(ln[5], []).append(ln)
    return [(" ".join(x[0] for x in segs), segs) for segs in rows.values()]


def _merge(blocks: list[dict], chars: list, txt: str) -> list[dict]:
    used: set[int] = set()
    units = []
    for b in blocks:
        x0, y0, x1, y1 = b["bbox"]
        idx = [
            k
            for k, c in enumerate(chars)
            if c
            and k not in used
            and x0 - PAD <= (c[1] + c[3]) / 2 <= x1 + PAD
            and y0 - PAD <= (c[2] + c[4]) / 2 <= y1 + PAD
        ]
        used.update(idx)
        lines = text_lines([(k, chars[k]) for k in idx], txt)
        tl = "\n".join(s for s, _ in text_rows(lines))
        kind = KIND.get(b["cls"], "body")
        if kind == "body" and ((y0 + y1) / 2 < EDGE or (y0 + y1) / 2 > 1 - EDGE) and not re.search(r"[가-힣A-Za-z]", b["text"]):
            kind = "header" if y0 < 0.5 else "footer"
        ocr_box = [(_plain(b["text"]), x0, y0, x1, y1, kind, "ocr")] if _norm(b["text"]) else []
        tl_boxes = [(s, *xy[:4], kind, "text_layer") for s, *xy in lines]
        ntl, nocr = _norm(tl), _norm(b["text"])
        o_only, t_only = Counter(nocr) - Counter(ntl), Counter(ntl) - Counter(nocr)
        sim = 1 - (sum(o_only.values()) + sum(t_only.values())) / max(1, len(nocr) + len(ntl))
        if len(ntl) < MIN_TL:
            text, boxes = b["text"], ocr_box
        elif b["cls"] in ("Picture", "Chart"):
            extra = sum(t_only.values()) >= MIN_TL
            text, boxes = b["text"] + ("\n\n" + tl if extra else ""), ocr_box + (tl_boxes if extra else [])
        elif any(0xE000 <= ord(ch) <= 0xF8FF for ch in tl):
            text, boxes = b["text"], ocr_box
        elif b["cls"] == "Table" or "\n|" in "\n" + b["text"]:
            text, boxes = b["text"], tl_boxes
        elif nocr and sim < LOW_SIM:
            text, boxes = b["text"], ocr_box
        else:
            text, boxes = tl, tl_boxes
        md = (
            "skip"
            if kind in ("header", "footer")
            else "heading"
            if b["cls"] in HEADER_CLASSES
            else "table"
            if "\n|" in "\n" + text
            else "para"
        )
        units.append({"cls": b["cls"], "md": md, "text": text, "boxes": boxes, "y": y0})

    for s, segs in text_rows(text_lines([(k, c) for k, c in enumerate(chars) if c and k not in used], txt)):
        if not _norm(s):
            continue
        cy = sum(x[2] + x[4] for x in segs) / 2 / len(segs)
        boxes = [(x[0], *x[1:5], "body", "text_layer") for x in segs]
        at = next((i for i, u in enumerate(units) if u["md"] != "skip" and u["y"] > cy), len(units))
        if at and units[at - 1].get("rows"):
            units[at - 1]["rows"].append(boxes)
            continue
        units.insert(at, {"cls": "Text", "md": "para", "rows": [boxes], "y": cy})
    for u in units:
        if u.get("rows"):
            _rows_text(u)
    return units


def _mark_running(pages: list[list[dict]]) -> None:
    key = lambda s: re.sub(r"\d+", "", _norm(s))
    edge = lambda b: (b[2] + b[4]) / 2 < EDGE or (b[2] + b[4]) / 2 > 1 - EDGE
    freq = Counter(k for units in pages for k in {key(b[0]) for u in units if u.get("rows") for b in u["boxes"] if edge(b)})
    many = max(3, 0.3 * len(pages))
    run = lambda b: edge(b) and (not key(b[0]) or freq[key(b[0])] >= many)
    for units in pages:
        for u in [u for u in units if u.get("rows")]:
            for row in u["rows"]:
                for bx in [bx for bx in row if run(bx)]:
                    units.append({"md": "skip", "boxes": [(*bx[:5], "header" if bx[2] < 0.5 else "footer", bx[6])], "y": bx[2]})
                    row.remove(bx)
            _rows_text(u)
        units[:] = [u for u in units if u["boxes"]]
        units.sort(
            key=lambda u: -1
            if u["md"] == "skip" and u["boxes"][0][5] == "header"
            else 1
            if u["md"] == "skip" and u["boxes"][0][5] == "footer"
            else 0
        )


def _rows_text(u: dict) -> None:
    u["rows"] = [r for r in u["rows"] if r]
    lines = [" ".join(b[0] for b in r) for r in u["rows"]]
    u["text"] = "\n".join(f"{'#' * lv} {ln}" if (lv := heading_level(ln)) else ln for ln in lines)
    u["boxes"] = [b for r in u["rows"] for b in r]


def _page_out(units: list[dict]) -> tuple[str, list[tuple]]:
    parts, boxes = [], []
    for u in units:
        boxes += [b for b in u["boxes"] if _norm(b[0])]
        if u["md"] == "skip" or not _norm(u["text"]):
            continue
        if u["md"] == "heading":
            title = re.sub(r"\s+", " ", u["text"].replace("**", "")).strip().lstrip("#").strip()
            parts.append(f"{'#' * (heading_level(title) or HEADER_CLASSES[u['cls']])} {title}")
            continue
        parts.append("\n".join(ln if ln.lstrip().startswith(("|", "#")) else _ocr_line(ln) for ln in u["text"].split("\n") if ln.strip()))
    return "\n\n".join(parts), boxes


def heading_level(line: str) -> int | None:
    s = line.strip()
    if not s or len(s) > 60 or CAPTION.match(s) or any(rx.search(s) for rx in NOT_HEADING):
        return None
    return next((lv for lv, rx in LEVELS if rx.match(s)), None)


def _ocr_line(ln: str) -> str:
    ln = re.sub(r"\s{2,}", " ", re.sub(r"^#{1,6}\s+", "", ln.strip()))
    ln = re.sub(r"\*\*\s+\*\*", " ", ln)
    return ln.replace("**", "") if ln.count("**") % 2 else ln


def _plain(s: str) -> str:
    s = re.sub(r"^\|?(\s*:?-{3,}:?\s*\|)+\s*$", "", s, flags=re.M)
    return re.sub(r"\s+", " ", re.sub(r"[|*#]+", " ", s)).strip()


def _norm(s: str) -> str:
    return "".join(MEANINGFUL.findall(s or ""))


def _ocr_page(im: Image.Image, *, ocr_url: str, timeout: int) -> tuple[list[dict], str | None]:
    raw, finish = _nemotron(_png(im), ocr_url=ocr_url, timeout=timeout)
    blocks = _read(raw)
    problem = "잘림" if finish == "length" else "반복" if _repeating(blocks) else None
    if problem:
        sblocks, sproblem = _split_read(im, 0.0, 1.0, 1, ocr_url=ocr_url, timeout=timeout)
        if any(_norm(b["text"]) for b in sblocks):
            blocks, problem = sblocks, sproblem
    if not problem and any(b["cls"] == "Table" for b in blocks):
        blocks = _second_pass(im, blocks, ocr_url=ocr_url, timeout=timeout)
    return blocks, problem


def _nemotron(png: bytes, *, ocr_url: str, timeout: int) -> tuple[str, str | None]:
    body = {
        "model": MODEL,
        "max_tokens": MAX_TOKENS,
        "temperature": 0,
        "top_k": 1,
        "repetition_penalty": 1.1,
        "skip_special_tokens": False,
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": PROMPT},
                    {"type": "image_url", "image_url": {"url": "data:image/png;base64," + base64.b64encode(png).decode()}},
                ],
            }
        ],
    }
    req = urllib.request.Request(
        f"{ocr_url}/chat/completions",
        json.dumps(body).encode("utf-8"),
        {"Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            ch = json.load(r)["choices"][0]
        if not (ch["message"].get("content") or "").strip():
            raise ValueError("빈 출력")
    except Exception as e:
        raise ConnectionError(f"OCR 서버 응답 실패: {e}") from e
    return ch["message"]["content"], ch.get("finish_reason")


def _read(raw: str) -> list[dict]:
    seen, blocks = set(), []
    for m in BLOCK_RX.finditer(raw):
        if m.groups() in seen:
            continue
        seen.add(m.groups())
        body = m.group(3).replace("<tbc>", "").strip()
        if "\\begin{tabular}" in body:
            body = _latex_tables_to_md(body)
        elif "<table" in body.lower():
            body = _tables_to_md(body).strip()
        else:
            body = re.sub(r"</?(sup|sub|b|i|u)\s*/?>", "", re.sub(r"<br\s*/?>", " ", body, flags=re.I))
        blocks.append({"cls": m.group(6), "bbox": [min(1.0, max(0.0, float(m.group(k)))) for k in (1, 2, 4, 5)], "text": body})
    if not seen:
        text = re.sub(r"<x_[^>]+>|<y_[^>]+>|<class_[^>]+>", "", raw).replace("<tbc>", "").strip()
        return [{"cls": "Text", "bbox": [0.0, 0.0, 1.0, 1.0], "text": text}] if text else []
    return blocks


def _repeating(blocks: list[dict]) -> bool:
    lines = [
        ln.strip()
        for b in blocks
        for ln in b["text"].split("\n")
        if not ln.lstrip().startswith("|") and len(MEANINGFUL.findall(re.sub(r"<[^>]+>", "", ln))) >= 6
    ]
    return max(Counter(lines).values(), default=0) > 3


def _split_read(im: Image.Image, y0: float, y1: float, depth: int, *, ocr_url: str, timeout: int) -> tuple[list[dict], str | None]:
    mid, half = (y0 + y1) / 2, (y1 - y0) * (0.5 + SPLIT_OVERLAP)
    top, p1 = _read_band(im, y0, y0 + half, depth, ocr_url=ocr_url, timeout=timeout)
    bottom, p2 = _read_band(im, y1 - half, y1, depth, ocr_url=ocr_url, timeout=timeout)
    out, seen = [], set()
    for b in [x for x in top if (x["bbox"][1] + x["bbox"][3]) / 2 < mid] + [x for x in bottom if (x["bbox"][1] + x["bbox"][3]) / 2 >= mid]:
        key = re.sub(r"\s+", "", b["text"])
        if key and key in seen:
            continue
        seen.add(key)
        out.append(b)
    return out, p1 or p2


def _read_band(im: Image.Image, y0: float, y1: float, depth: int, *, ocr_url: str, timeout: int) -> tuple[list[dict], str | None]:
    py0, py1 = int(y0 * im.height), min(im.height, int(y1 * im.height) + 1)
    if py1 - py0 < SPLIT_MIN_PX:
        return [], None
    try:
        raw, finish = _nemotron(_png(im.crop((0, py0, im.width, py1))), ocr_url=ocr_url, timeout=timeout)
        read = _read(raw)
    except Exception as e:
        return [], f"분할 판독 오류: {str(e)[:100]}"
    problem = "잘림" if finish == "length" else "반복" if _repeating(read) else None
    if problem and depth < SPLIT_DEPTH and (py1 - py0) // 2 >= SPLIT_MIN_PX:
        return _split_read(im, y0, y1, depth + 1, ocr_url=ocr_url, timeout=timeout)
    h, top = (py1 - py0) / im.height, py0 / im.height
    return [{**b, "bbox": [b["bbox"][0], top + b["bbox"][1] * h, b["bbox"][2], top + b["bbox"][3] * h]} for b in read], problem


def _second_pass(im: Image.Image, blocks: list[dict], *, ocr_url: str, timeout: int) -> list[dict]:
    photos = _photo_boxes(im)
    out = []
    for b in blocks:
        if b["cls"] != "Table":
            out.append(b)
            continue
        x0, y0, x1, y1 = b["bbox"]
        px0, py0 = max(0, int((x0 - TABLE_PAD) * im.width)), max(0, int((y0 - TABLE_PAD) * im.height))
        px1, py1 = min(im.width, int((x1 + TABLE_PAD) * im.width) + 1), min(im.height, int((y1 + TABLE_PAD) * im.height) + 1)
        if px1 - px0 < 32 or py1 - py0 < 32:
            out.append(b)
            continue
        crop = im.crop((px0, py0, px1, py1))
        for qx0, qy0, qx1, qy1 in photos:
            ax0, ay0, ax1, ay1 = max(qx0, px0) + 3, max(qy0, py0) + 3, min(qx1, px1) - 3, min(qy1, py1) - 3
            if ax1 > ax0 and ay1 > ay0:
                crop.paste((255, 255, 255), (ax0 - px0, ay0 - py0, ax1 - px0, ay1 - py0))
        try:
            raw, finish = _nemotron(_png(crop), ocr_url=ocr_url, timeout=timeout)
            if finish == "length":
                raise ValueError("2차 판독 잘림")
            read = _read(raw)
        except Exception:
            out.append(b)
            continue
        cw, chh = (px1 - px0) / im.width, (py1 - py0) / im.height
        new = []
        for x in read:
            sx0, sy0, sx1, sy1 = x["bbox"]
            q = [px0 / im.width + sx0 * cw, py0 / im.height + sy0 * chh, px0 / im.width + sx1 * cw, py0 / im.height + sy1 * chh]
            if x["cls"] not in ("Page-header", "Page-footer") and x0 <= (q[0] + q[2]) / 2 <= x1 and y0 <= (q[1] + q[3]) / 2 <= y1:
                new.append({**x, "bbox": q})
        out.extend(new if _better_table(b["text"], new) else [b])
    return out


def _better_table(old: str, new: list[dict]) -> bool:
    if not any(x["cls"] == "Table" for x in new):
        return False
    a, b = Counter(MEANINGFUL.findall(old)), Counter(MEANINGFUL.findall("".join(x["text"] for x in new)))
    total = sum(a.values())
    kept = sum(min(c, b[k]) for k, c in a.items())
    return sum(b.values()) > total and (not total or kept >= TABLE_KEEP * total)


def _png(im: Image.Image) -> bytes:
    buf = BytesIO()
    im.save(buf, "PNG")
    return buf.getvalue()


def _blank(im: Image.Image) -> bool:
    hist = im.histogram()
    dark = sum(sum(hist[c * 256 : c * 256 + 200]) for c in range(3))
    return dark / max(1, im.width * im.height * 3) < BLANK_INK


def _photo_boxes(im: Image.Image) -> list[tuple[int, int, int, int]]:
    c, w, h, d = 16, im.width, im.height, im.tobytes()
    cells = {}
    for gy in range(h // c):
        for gx in range(w // c):
            hit = dark = rough = n = 0
            px = []
            for yy in range(gy * c + 2, gy * c + c, 4):
                a, prev = (yy * w + gx * c + 2) * 3, None
                for k in range(4):
                    i = a + k * 12
                    r, g, bb = d[i], d[i + 1], d[i + 2]
                    hi, lo, lum = max(r, g, bb), min(r, g, bb), (r + g + bb) // 3
                    n += 1
                    hit += hi - lo > 40 or (40 < lo and hi < 215)
                    dark += lo < 215
                    px.append((lum, r, g, bb))
                    if prev is not None:
                        rough += abs(lum - prev) > 20
                    prev = lum
            color = hit >= 0.6 * n
            if color or dark >= 0.9 * n:
                cells[(gx, gy)] = (color, rough / max(1, n - n // 4), _cell_bg(px))
    boxes, seen = [], set()
    for start in cells:
        if start in seen:
            continue
        stack, comp = [start], []
        seen.add(start)
        while stack:
            x, y = stack.pop()
            comp.append((x, y))
            for nb in ((x + 1, y), (x - 1, y), (x, y + 1), (x, y - 1)):
                if nb in cells and nb not in seen:
                    seen.add(nb)
                    stack.append(nb)
        xs, ys = [q[0] for q in comp], [q[1] for q in comp]
        bw, bh = max(xs) - min(xs) + 1, max(ys) - min(ys) + 1
        area = bw * bh * c * c
        if area < 0.01 * w * h or area > 0.6 * w * h or len(comp) < 0.5 * bw * bh:
            continue
        if len(comp) >= 0.9 * bw * bh:
            members = set(comp)
            inner = [q for q in comp if all(nb in members for nb in ((q[0] + 1, q[1]), (q[0] - 1, q[1]), (q[0], q[1] + 1), (q[0], q[1] - 1)))]
            if _flat(cells[q][2] for q in (inner or comp)):
                continue
        if sum(cells[q][0] for q in comp) / len(comp) >= 0.3 or sum(cells[q][1] for q in comp) / len(comp) >= 0.1:
            boxes.append((min(xs) * c, min(ys) * c, (max(xs) + 1) * c, (max(ys) + 1) * c))
    return boxes


def _cell_bg(px: list[tuple]) -> tuple | None:
    med = sorted(p[0] for p in px)[len(px) // 2]
    near = [p for p in px if abs(p[0] - med) <= 16]
    if len(near) < 0.6 * len(px):
        return None
    return tuple(sum(p[k] for p in near) / len(near) for k in (1, 2, 3))


def _flat(colors) -> bool:
    colors = list(colors)
    cs = [x for x in colors if x]
    if not cs:
        return False
    med = [sorted(x[k] for x in cs)[len(cs) // 2] for k in range(3)]
    return sum(1 for x in cs if max(abs(x[k] - med[k]) for k in range(3)) <= 16) >= 0.85 * len(colors)


LATEX_SYMBOLS = {
    "times": "×", "pm": "±", "mp": "∓", "leq": "≤", "le": "≤", "geq": "≥", "ge": "≥", "neq": "≠", "ne": "≠",
    "approx": "≈", "sim": "~", "simeq": "≃", "cdot": "·", "circ": "°", "degree": "°", "div": "÷", "infty": "∞",
    "rightarrow": "→", "to": "→", "leftarrow": "←", "Rightarrow": "⇒", "uparrow": "↑", "downarrow": "↓",
    "alpha": "α", "beta": "β", "gamma": "γ", "delta": "δ", "Delta": "Δ", "theta": "θ", "lambda": "λ", "mu": "μ",
    "pi": "π", "rho": "ρ", "sigma": "σ", "Sigma": "Σ", "tau": "τ", "phi": "φ", "omega": "ω", "Omega": "Ω",
    "sum": "Σ", "sqrt": "√", "partial": "∂", "percent": "%", "ldots": "…", "cdots": "⋯", "dots": "…",
}
SUPERSCRIPT = str.maketrans("0123456789+-()n", "⁰¹²³⁴⁵⁶⁷⁸⁹⁺⁻⁽⁾ⁿ")
SUBSCRIPT = str.maketrans("0123456789+-()", "₀₁₂₃₄₅₆₇₈₉₊₋₍₎")
TABULAR = re.compile(r"\\begin\{tabular\}.*?(?:\\end\{tabular\}|$)", re.S)
SPAN_MAX = 200
MULTICOLUMN = re.compile(r"\\multicolumn\{(\d+)\}\{(?:[^{}]|\{[^{}]*\})*\}\{(.*)\}$", re.S)
MULTIROW = re.compile(r"\\multirow(?:\[[^\]]*\])?\{(\d+)\}(?:\[[^\]]*\])?\{[^{}]*\}\{(.*)\}$", re.S)


def _latex_tables_to_md(body: str) -> str:
    out, pos = [], 0
    for m in TABULAR.finditer(body):
        seg = body[pos : m.start()]
        out += [_latex_text(seg) if "\\" in seg else seg.strip(), _latex_table(m.group(0))]
        pos = m.end()
    rest = body[pos:]
    out.append(_latex_text(rest) if "\\" in rest else rest.strip())
    return "\n\n".join(x for x in out if x)


def _latex_text(s: str) -> str:
    s = re.sub(r"\\(?:textbf|textit|underline|emph|text|mathrm|mathbf|operatorname)\{([^{}]*)\}", r"\1", s)
    s = re.sub(r"\\([%&_#$])", r"\1", s).replace("$", "")
    s = re.sub(r"\\([A-Za-z]+)", lambda m: LATEX_SYMBOLS.get(m.group(1), m.group(0)), s)
    sup = lambda t: (
        t.translate(SUPERSCRIPT)
        if re.fullmatch(r"[0-9+\-()n]+", t)
        else t
        if not re.search(r"[A-Za-z0-9]", t)
        else "^" + t
    )
    sub = lambda t: t.translate(SUBSCRIPT) if re.fullmatch(r"[0-9+\-()]+", t) else t
    s = re.sub(r"\^\{([^{}]*)\}|\^([0-9A-Za-z])", lambda m: sup(m.group(1) if m.group(1) is not None else m.group(2)), s)
    s = re.sub(r"_\{([^{}]*)\}|_([0-9])", lambda m: sub(m.group(1) if m.group(1) is not None else m.group(2)), s)
    s = re.sub(r"\\[A-Za-z]+\s*", " ", s)
    return re.sub(r"\s+", " ", s.replace("{", "").replace("}", "")).strip()


def _latex_table(tex: str) -> str:
    m = re.search(r"\\begin\{tabular\}\s*(?:\{(?:[^{}]|\{[^{}]*\})*\})?(.*?)(?:\\end\{tabular\}|$)", tex, re.S)
    body = re.sub(r"\\(?:hline|toprule|midrule|bottomrule)|\\cline\{[^}]*\}", "", m.group(1) if m else tex)
    rows = [r for r in re.split(r"\\\\(?:\s*\[[^\]]*\])?", body) if r.strip()]
    cells, down = [], {}
    for r, row in enumerate(rows):
        out, c = [], 0
        for cell in re.split(r"(?<!\\)&", row):
            cell, cs, rs = cell.strip(), 1, 1
            for _ in range(2):
                mc = MULTICOLUMN.match(cell)
                if mc:
                    cs, cell = min(int(mc.group(1)), SPAN_MAX), mc.group(2).strip()
                    continue
                mr = MULTIROW.match(cell)
                if mr:
                    rs, cell = min(int(mr.group(1)), SPAN_MAX), mr.group(2).strip()
                    continue
                break
            text = _latex_text(cell)
            free = []
            for q in range(cs):
                col = c + q
                if not text and col in down:
                    out.append(down[col][0])
                    k = down[col][2]
                    r0, c0, rs0, cs0, v = cells[k]
                    if r0 + rs0 == r:
                        cells[k] = (r0, c0, rs0 + 1, cs0, v)
                    elif r0 + rs0 < r:
                        cells.append((r, col, 1, 1, v))
                        down[col] = (*down[col][:2], len(cells) - 1)
                else:
                    out.append(text)
                    free.append(col)
            if len(free) == cs:
                cells.append((r, c, 1, cs, text))
                if rs > 1:
                    for col in free:
                        down[col] = (text, rs, len(cells) - 1)
            else:
                cells.extend((r, col, 1, 1, "") for col in free)
            c += cs
        for col in list(down):
            v, n, k = down[col]
            if n <= 1 or (col < len(out) and out[col] != v):
                del down[col]
            else:
                down[col] = (v, n - 1, k)
    return _span_table(cells)


class _TableGrid(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.depth, self.rows, self.cell, self.span = 0, [], None, (1, 1)

    def handle_starttag(self, tag, attrs):
        if tag == "table":
            self.depth += 1
        elif self.depth == 1 and tag == "tr":
            self.rows.append([])
        elif self.depth == 1 and tag in ("td", "th"):
            a = dict(attrs)
            num = lambda k: max(1, int(re.sub(r"\D", "", a.get(k) or "1") or 1))
            self.cell, self.span = [], (min(num("rowspan"), SPAN_MAX), min(num("colspan"), SPAN_MAX))
        elif tag == "br" and self.cell is not None:
            self.cell.append(" ")

    def handle_endtag(self, tag):
        if tag == "table":
            self.depth -= 1
        elif self.depth == 1 and tag in ("td", "th") and self.cell is not None:
            if not self.rows:
                self.rows.append([])
            self.rows[-1].append((re.sub(r"\s+", " ", "".join(self.cell)).strip(), *self.span))
            self.cell = None

    def handle_data(self, data):
        if self.cell is not None:
            self.cell.append(data)


def _tables_to_md(md: str) -> str:
    out, i, low = [], 0, md.lower()
    while (s := low.find("<table", i)) >= 0:
        depth, j = 0, s
        while True:
            nxt_open, nxt_close = low.find("<table", j + 1), low.find("</table>", j + 1)
            if nxt_close < 0:
                nxt_close = len(md)
                break
            if 0 <= nxt_open < nxt_close:
                depth, j = depth + 1, nxt_open
            elif depth:
                depth, j = depth - 1, nxt_close
            else:
                break
        e = min(len(md), nxt_close + len("</table>"))
        p = _TableGrid()
        p.feed(md[s:e])
        taken, cells = set(), []
        for r, row in enumerate(p.rows):
            c = 0
            for text, rs, cs in row:
                while (r, c) in taken:
                    c += 1
                taken.update((r + dr, c + dc) for dr in range(rs) for dc in range(cs))
                cells.append((r, c, rs, cs, text))
                c += cs
        out += [md[i:s], "\n\n" + _span_table(cells) + "\n\n"]
        i = e
    out.append(md[i:])
    return "".join(out)


def _span_table(cells: list[tuple]) -> str:
    if not cells:
        return ""
    nr = max(r + rs for r, _, rs, _, _ in cells)
    nc = max(c + cs for _, c, _, cs, _ in cells)
    mat = [[""] * nc for _ in range(nr)]
    for r, c, rs, cs, t in cells:
        for dr in range(rs):
            for dc in range(cs):
                mat[r + dr][c + dc] = ""
        mat[r][c] = t
    return matrix_to_md(mat)


def matrix_to_md(mat: list[list[str]]) -> str:
    nc = max((len(row) for row in mat), default=0)
    mat = [[re.sub(r"\s+", " ", v).strip().replace("|", "/") for v in row] + [""] * (nc - len(row)) for row in mat]
    mat = [row for row in mat if any(row)]
    if not mat:
        return ""
    return "\n".join(
        ["| " + " | ".join(mat[0]) + " |", "|" + "---|" * nc] + ["| " + " | ".join(row) + " |" for row in mat[1:]]
    )
