from __future__ import annotations

import math
import posixpath
import re
import zipfile
from collections import Counter
from datetime import date, datetime, timedelta
from pathlib import Path
from xml.etree import ElementTree

import xlrd

from shyrag.config import RagConfig, resolve_config
from shyrag.errors import ParseError
from shyrag.types import ColumnInfo, ParsedDocument, Sheet, SheetRow
from shyrag.validate import _check_zip

NUM = re.compile(r"^([-+]?(?:\d{1,3}(?:,\d{3})+|0|[1-9]\d*)(?:\.\d+)?)\s*([^\d\s.,+\-][^\d]{0,7})?$")
DATE = re.compile(r"^(\d{4})\s*([-./년])\s*(\d{1,2})\s*[-./월]\s*(\d{1,2})\s*일?\.?(?:\s+(\d{1,2}:\d{2}(?::\d{2})?))?$")
DATE8 = re.compile(r"^(\d{4})(\d{2})(\d{2})$")
DATE_COL = re.compile(r"일시|일자|날짜|년월일|일$|date", re.I)
UNIT_IN_NAME = re.compile(r"[(\[]\s*(?:단위\s*[:：]?\s*)?([^()\[\]\d]{1,6})\s*[)\]]\s*$")
ERROR = re.compile(r"^#(?:N/A|DIV/0!|GETTING_DATA|[A-Z]+[!?])$")
TYPED = 0.9
HEAD_ROWS = 20


def parse(src: str | Path, *, config: RagConfig | None = None) -> ParsedDocument:
    cfg = resolve_config(config)
    path = Path(src)
    if not path.is_file():
        raise FileNotFoundError(f"파일이 없습니다: {path}")
    if path.suffix.lower() == ".xlsx":
        _check_zip("xlsx", path, cfg.unzip_max_mb)

    try:
        raw_sheets = _sheets(path)
    except ParseError:
        raise
    except Exception as e:
        raise ParseError(f"Excel 파일을 읽을 수 없습니다: {e}") from e
    if not raw_sheets:
        raise ParseError("시트가 없습니다")

    sheets: list[Sheet] = []
    no_cache = lost = odd = 0
    empty_sheet_names: list[str] = []

    for sheet_no, (name, grid, formula_rows) in enumerate(raw_sheets, start=1):
        no_cache += sum(formula_rows.values())
        header, rows, n_lost = _header(grid, formula_rows)
        lost += n_lost
        columns: list[ColumnInfo] = []
        parsed_cols: list[list] = []
        for c, col in enumerate(header):
            vals = [row[c] if c < len(row) else "" for _, row in rows]
            info, conv, n_odd = _column(col, vals)
            odd += n_odd
            columns.append(info)
            parsed_cols.append(conv)

        items: list[SheetRow] = []
        for k, (r_no, row) in enumerate(rows):
            cells = {col: parsed_cols[c][k] for c, col in enumerate(header) if parsed_cols[c][k] not in (None, "")}
            text = " | ".join(
                f"{col} {row[c]}" for c, col in enumerate(header) if c < len(row) and row[c] and row[c] != "-"
            )
            items.append(SheetRow(row_no=r_no, cells=cells, text=text))

        if not items:
            empty_sheet_names.append(name)
        sheets.append(Sheet(sheet_no=sheet_no, name=name, columns=columns, rows=items, row_count=len(items)))

    warnings: list[str] = []
    if empty_sheet_names:
        warnings.append(f"행이 없는 시트 {len(empty_sheet_names)}개: {', '.join(empty_sheet_names[:10])}")
    if no_cache:
        warnings.append(f"수식 값 없음 {no_cache}칸(엑셀로 다시 저장 필요)")
    if lost:
        warnings.append(f"머리행 위 {lost}줄 제외")
    if odd:
        warnings.append(f"열 단위와 다른 칸 {odd}개(숫자로 쓰지 않고 글로 남김)")

    return ParsedDocument(format="excel", sheets=sheets, warnings=warnings)


def _column(name: str, vals: list[str]) -> tuple[ColumnInfo, list, int]:
    filled = [v for v in vals if v and v != "-" and not ERROR.match(v)]
    date_col = bool(DATE_COL.search(name))
    dated = [_date(v, date_col) for v in filled]
    nums = [NUM.match(v.strip()) for v in filled]
    m = UNIT_IN_NAME.search(name)
    unit = m.group(1).strip() if m else None
    if filled and sum(d is not None for d in dated) >= TYPED * len(filled):
        return ColumnInfo(name=name, type="date", unit=None), [_date(v, date_col) or v for v in vals], 0
    if filled and sum(n is not None for n in nums) >= TYPED * len(filled):
        unit = unit or Counter((n.group(2) or "").strip() for n in nums if n).most_common(1)[0][0] or None
        conv, odd = [], 0
        for v in vals:
            n = NUM.match(v.strip()) if v else None
            ok = n and (n.group(2) or "").strip() in ("", unit)
            odd += bool(n and not ok)
            x = float(n.group(1).replace(",", "")) if ok else math.inf
            conv.append((int(x) if x.is_integer() and abs(x) < 2**53 else x) if math.isfinite(x) else v)
        return ColumnInfo(name=name, type="number", unit=unit), conv, odd
    return ColumnInfo(name=name, type="text", unit=unit), list(vals), 0


def _date(v: str, date_col: bool) -> str | None:
    s = v.strip()
    m = DATE.match(s)
    y = mo = d = None
    if m:
        y, mo, d = m.group(1), m.group(3), m.group(4)
    elif date_col and (m8 := DATE8.match(s)):
        y, mo, d = m8.groups()
    elif date_col and re.fullmatch(r"\d{5}(\.\d+)?", s) and 20000 <= float(s) <= 80000:
        return (datetime(1899, 12, 30) + timedelta(days=float(s))).strftime("%Y-%m-%d")
    elif re.fullmatch(r"\d{4}-\d{2}-\d{2}( \d{2}:\d{2}:\d{2})?", s):
        return s
    if y is None:
        return None
    try:
        out = date(int(y), int(mo), int(d)).strftime("%Y-%m-%d")
    except ValueError:
        return None
    return out + (f" {m.group(5)}" if m and m.group(5) else "")


def _sheets(src: Path) -> list[tuple[str, list[list[str]], dict[int, int]]]:
    sheets = []
    if src.suffix.lower() == ".xls":
        book = xlrd.open_workbook(str(src), formatting_info=True)
        for sh in book.sheets():
            grid = [[_xls_cell(cell, book.datemode) for cell in sh.row(r)] for r in range(sh.nrows)]
            for rlo, rhi, clo, chi in sh.merged_cells:
                _spread(grid, rlo, rhi, clo, chi)
            sheets.append((sh.name, grid, {}))
        return sheets
    import openpyxl

    uncached = _uncached(src)
    wb = openpyxl.load_workbook(src, data_only=True)
    try:
        for ws in wb.worksheets:
            grid = [[] for _ in range(max((r for r, _ in ws._cells), default=0))]
            for (r, c), cell in sorted(ws._cells.items()):
                grid[r - 1] += [""] * (c - 1 - len(grid[r - 1])) + [_cell(cell.value)]
            for rng in ws.merged_cells.ranges:
                _spread(grid, rng.min_row - 1, rng.max_row, rng.min_col - 1, rng.max_col)
            sheets.append((ws.title, grid, uncached.get(ws.title, {})))
    finally:
        wb.close()
    return sheets


def _xls_cell(cell, datemode: int) -> str:
    if cell.ctype == xlrd.XL_CELL_DATE:
        return _cell(xlrd.xldate_as_datetime(cell.value, datemode))
    if cell.ctype == xlrd.XL_CELL_ERROR:
        return xlrd.error_text_from_code.get(cell.value, "#ERROR!")
    return _cell(cell.value)


def _uncached(src: Path) -> dict[str, dict[int, int]]:
    out: dict[str, dict[int, int]] = {}
    local = lambda tag: tag.rpartition("}")[2]
    with zipfile.ZipFile(src) as z:
        rels = {e.get("Id"): e.get("Target") for e in ElementTree.fromstring(z.read("xl/_rels/workbook.xml.rels"))}
        for sh in ElementTree.fromstring(z.read("xl/workbook.xml")).iter():
            if local(sh.tag) != "sheet":
                continue
            target = rels[next(v for k, v in sh.attrib.items() if local(k) == "id")]
            rows = out.setdefault(sh.get("name"), {})
            r = -1
            with z.open(posixpath.normpath(target[1:] if target.startswith("/") else "xl/" + target)) as f:
                for event, e in ElementTree.iterparse(f, ("start", "end")):
                    if event == "start" and local(e.tag) == "row":
                        r = int(e.get("r", r + 2)) - 1
                    elif event == "end" and local(e.tag) == "c":
                        kids = {local(k.tag): k for k in e}
                        v = kids.get("v")
                        if "f" in kids and (v is None or e.get("t") != "str" and not (v.text or "").strip()):
                            rows[r] = rows.get(r, 0) + 1
                    elif event == "end" and local(e.tag) == "row":
                        e.clear()
    return out


def _spread(grid: list[list[str]], rlo: int, rhi: int, clo: int, chi: int) -> None:
    v = grid[rlo][clo] if rlo < len(grid) and clo < len(grid[rlo]) else ""
    for r in range(rlo, min(rhi, len(grid))):
        for c in range(clo, min(chi, len(grid[r]))):
            grid[r][c] = v


def _cell(v) -> str:
    if v is None:
        return ""
    if isinstance(v, float) and v.is_integer():
        v = int(v)
    if isinstance(v, datetime):
        return v.strftime("%Y-%m-%d %H:%M:%S" if (v.hour or v.minute or v.second) else "%Y-%m-%d")
    if isinstance(v, date):
        return v.strftime("%Y-%m-%d")
    return re.sub(r"\s+", " ", str(v)).strip()


def _header(grid: list[list[str]], keep: dict[int, int]) -> tuple[list[str], list[tuple[int, list[str]]], int]:
    width = max(map(len, grid), default=0)
    if not width:
        return [], [], 0
    cols = [[row[c] for row in grid if c < len(row) and row[c] and row[c] != "-"] for c in range(width)]
    num_cols: list[int] = []
    most = max(map(len, cols), default=0)
    for c, vals in enumerate(cols):
        if num_cols and len(vals) <= 0.05 * most and not any(c < len(r) and r[c] for r in grid[:HEAD_ROWS]):
            break
        if (_ratio(vals) or 0) > 0.5:
            num_cols.append(c)

    share = lambda i: _ratio([grid[i][c] for c in num_cols if c < len(grid[i])])
    kinds = lambda i: len(set(filter(None, grid[i])))
    data = lambda i: sum(map(bool, grid[i])) >= 2 and ((share(i) or 0) > 0.5 or (_ratio(grid[i]) or 0) > 0.5)
    head = lambda i: 0 <= i < len(grid) and not data(i) and _names(grid[i]) and (not num_cols or share(i) is not None)
    title = lambda i: kinds(i) == 1 and not _ratio(grid[i])
    first = next((i for i in range(min(HEAD_ROWS, len(grid))) if data(i)), None)
    block: list[int] = []
    if first is None:
        h = _header_index(grid)
        block = [h] if h is not None else []
        while (
            block
            and len(block) < 3
            and block[-1] + 1 < len(grid)
            and _names(low := grid[block[-1] + 1])
            and _sub(grid[block[-1]], low)
        ):
            block.append(block[-1] + 1)
        first = block[-1] + 1 if block else 0
    else:
        i = first + 1 if _ratio(grid[first]) == 1 and head(first + 1) and not any(map(head, range(first))) else first - 1
        while i >= 0 and not head(i):
            i -= 1
        while i > 0 and head(i - 1) and not _upper(grid[i - 1], grid[i]):
            i -= 1
        while i >= 0 and len(block) < 3 and head(i) and (not block or _upper(grid[i], grid[block[0]])):
            block.insert(0, i)
            i -= 1
        first = block[-1] + 1 if block else next((i + 1 for i in range(first - 1, -1, -1) if title(i)), 0)

    lost = sum(1 for i in range(block[0] if block else first) if kinds(i) and not title(i))
    rows = [(r + 1, row) for r, row in enumerate(grid) if r >= first and (any(v and v != "-" for v in row) or r in keep)]
    names = []
    for c in range(width):
        parts = []
        for v in (grid[i][c] if c < len(grid[i]) else "" for i in block):
            if v and (not parts or parts[-1] != v):
                parts.append(v)
        names.append(" ".join(parts) or f"열{c + 1}")
    taken, header = set(names), []
    for v in names:
        name, k = v, 1
        while name in header or (k > 1 and name in taken):
            k += 1
            name = f"{v}{k}"
        header.append(name)
    return header, rows, lost


def _names(row: list[str]) -> bool:
    return len(set(filter(None, row))) >= 2 and (_ratio(row) or 0.0) < 0.5


def _ratio(vals: list[str]) -> float | None:
    vals = [v for v in vals if v and v != "-"]
    return sum(map(_typed, vals)) / len(vals) if vals else None


def _upper(up: list[str], low: list[str]) -> bool:
    return _same(up, low) and all(c < len(up) and up[c] for c, v in enumerate(low) if v)


def _same(up: list[str], low: list[str]) -> bool:
    return any(v and c < len(up) and up[c] == v for c, v in enumerate(low))


def _sub(up: list[str], low: list[str]) -> bool:
    up = up + [""] * (len(low) - len(up))
    span = lambda c: up[c] and up[c] in up[max(c - 1, 0) : c] + up[c + 1 : c + 2]
    return _same(up, low) and all(span(c) for c, v in enumerate(low) if v and v != up[c])


def _typed(v: str) -> bool:
    return bool((m := NUM.match(v)) and not m.group(2)) or _date(v, False) is not None or bool(ERROR.match(v))


def _header_index(grid: list[list[str]]) -> int | None:
    counts = [len({v for v in row if v}) for row in grid]
    body = sorted(n for n in counts if n >= 2)
    if not body:
        return None
    typical = body[len(body) // 2]
    return next((i for i, n in enumerate(counts[:HEAD_ROWS]) if n >= max(2, 0.6 * typical)), None)
