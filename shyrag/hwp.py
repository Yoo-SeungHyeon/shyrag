from __future__ import annotations

import json
import logging
import re
import tempfile
from pathlib import Path

from shyrag import _tools_client
from shyrag._align import align, build_pages, is_blank_png, is_title, norm, page_list
from shyrag.config import RagConfig, resolve_config
from shyrag.errors import ParseError, RenderError
from shyrag.types import ParsedDocument, RenderResult
from shyrag.validate import _check_zip

log = logging.getLogger(__name__)

WIDTH = 1664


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
    if path.suffix.lower() == ".hwpx":
        _check_zip("hwpx", path, cfg.unzip_max_mb)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    pages = _tools_client.hwp_render(path, out, width=WIDTH, layout_only=False, config=cfg)
    image_paths = sorted((p for p in out.glob("*.png") if p.stem.isdigit()), key=lambda p: int(p.stem))
    if len(image_paths) != pages:
        raise RenderError(f"쪽 수가 맞지 않습니다: 원본 {pages}쪽, 그림 {len(image_paths)}장")

    blank = [int(p.stem) for p in image_paths if is_blank_png(p)]
    warnings = [f"렌더링: 빈 쪽 {page_list(blank)}"] if blank else []
    return RenderResult(
        format="hwp",
        pages=pages,
        out_dir=out,
        image_paths=image_paths,
        blank_pages=blank,
        layout_dir=out / "layout",
        warnings=warnings,
    )


def parse(
    src: str | Path,
    *,
    layout_dir: str | Path | None = None,
    config: RagConfig | None = None,
) -> ParsedDocument:
    cfg = resolve_config(config)
    path = Path(src)
    if not path.is_file():
        raise FileNotFoundError(f"파일이 없습니다: {path}")
    if path.suffix.lower() == ".hwpx":
        _check_zip("hwpx", path, cfg.unzip_max_mb)

    if layout_dir is not None:
        return _parse_with_layout(path, Path(layout_dir), config=cfg)

    with tempfile.TemporaryDirectory(prefix="rag-hwp-") as td:
        out = Path(td)
        _tools_client.hwp_render(path, out, width=WIDTH, layout_only=True, config=cfg)
        return _parse_with_layout(path, out / "layout", config=cfg)


def _parse_with_layout(src: Path, layout: Path, *, config: RagConfig) -> ParsedDocument:
    trees = sorted((f for f in layout.glob("*.json") if f.stem.isdigit()), key=lambda f: int(f.stem))
    if not trees:
        raise ParseError(f"HWP 쪽 배치(layout)가 없습니다: {layout}")
    try:
        rpages = [_tree_lines(json.loads(f.read_text(encoding="utf-8"))) for f in trees]
    except (OSError, ValueError, KeyError, TypeError) as e:
        raise ParseError(f"HWP 쪽 배치(layout)가 깨졌습니다: {e!r}") from None

    md = re.sub(r"!\[[^\]]*\]\([^)]*\)", "", _tools_client.hwp_kordoc(src, config=config))
    lines = md.splitlines()
    page_of, titles = align(lines, [norm(" ".join(l[1] for l in p)) for p in rpages])
    mds: list[list[str]] = [[] for _ in rpages]
    for line, p in zip(lines, page_of):
        mds[p].append(line)

    depth = 0
    for m in mds:
        if not any(x.strip() for x in m):
            continue
        opened = d = depth
        for close in re.findall(r"<(/?)table[\s>]", "\n".join(m), re.I):
            if not close:
                d += 1
            elif d:
                d -= 1
            else:
                opened += 1
        m[:0] = ["<table>"] * opened
        m += ["</table>"] * d
        depth = d

    body = [[l[1] for l in p if l[0] not in ("header", "footer")] for p in rpages]
    filled = [i for i, m in enumerate(mds) if body[i] and not any(norm(x) for x in m)]
    for i in filled:
        if i > 0 and mds[i - 1] is not body[i - 1]:
            have = [norm(x) for x in mds[i - 1]]
            miss: set[int] = set()
            for k, n in sorted(enumerate(map(norm, body[i - 1])), key=lambda x: -len(x[1])):
                j = next((j for j, h in enumerate(have) if n in h), None)
                if j is None:
                    miss.add(k)
                else:
                    have[j] = have[j].replace(n, " ", 1)
            mds[i - 1] += [t for k, t in enumerate(body[i - 1]) if k in miss]
        mds[i] = body[i]

    warnings: list[str] = []
    if filled:
        log.warning("%s: kordoc 글이 없어 rhwp 글을 쓴 쪽 %d개 (%d~%d쪽 등)", src.name, len(filled), filled[0] + 1, filled[-1] + 1)
        warnings.append(
            f"kordoc 이 {filled[0] + 1:,}쪽부터 글을 읽지 못해 {len(filled):,}쪽은 rhwp 줄 글로 채움(표·제목 구조 없음)"
        )

    raw_pages: list[tuple[str, list[tuple]]] = []
    for i, p in enumerate(rpages):
        title_left = [t for j, t in titles if j == i]
        boxes = [
            (text, x0, y0, x1, y1, "title" if kind == "body" and title_left and is_title(text, title_left) else kind, "rhwp")
            for kind, text, x0, y0, x1, y1 in p
        ]
        raw_pages.append(("\n".join(mds[i]).strip("\n"), boxes))

    pages = build_pages(raw_pages, warnings)
    return ParsedDocument(format="hwp", pages=pages, warnings=warnings)


def _tree_lines(tree: dict) -> list[tuple]:
    w, h = tree["bbox"]["w"], tree["bbox"]["h"]
    out = []

    def walk(n: dict, kind: str) -> None:
        if n["type"] == "TextLine":
            runs = [r for r in n.get("children", ()) if r["type"] == "TextRun"]
            ink = [r["bbox"] for r in runs if r.get("text", "").strip()]
            if not ink:
                return
            x0, y0 = min(b["x"] for b in ink) / w, min(b["y"] for b in ink) / h
            x1, y1 = max(b["x"] + b["w"] for b in ink) / w, max(b["y"] + b["h"] for b in ink) / h
            if x0 >= 1 or y0 >= 1 or x1 <= 0 or y1 <= 0:
                return
            if kind == "master":
                kind = "header" if y0 + y1 < 1 else "footer"
            out.append((kind, "".join(r.get("text", "") for r in runs).strip(), max(x0, 0), max(y0, 0), min(x1, 1), min(y1, 1)))
            return
        kind = {"Header": "header", "Footer": "footer", "MasterPage": "master"}.get(
            n["type"], "table" if n["type"] == "Cell" and kind == "body" else kind
        )
        for c in n.get("children", ()):
            walk(c, kind)

    walk(tree, "body")
    return out
