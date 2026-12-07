from __future__ import annotations

import math
import re
from datetime import date
from typing import Any, Sequence

from shyrag.types import ParsedDocument, Sheet, SheetQueryResult

ROWS_MAX = 200
GROUPS_MAX = 100
DATE_NAME = re.compile(r"일시|일자|날짜|date", re.I)
VIRTUAL = {
    "연도": "year", "년도": "year", "연별": "year", "년별": "year", "year": "year",
    "연월": "month", "년월": "month", "월": "month", "월별": "month", "month": "month",
}
NO_DATE = "(날짜 없음)"
NUM = re.compile(r"[-+]?(?:\d{1,3}(?:,\d{3})+|0|[1-9]\d*)(?:\.\d+)?")
OPS = ("eq", "ne", "contains", "gte", "lte", "between")
DAY = re.compile(r"\s*(\d{4})([-./]?)(\d{1,2})\2(\d{1,2})\.?(?:[ T]+\d{1,2}:\d{2}(?::\d{2}(?:\.\d+)?)?)?\s*")


def query_sheet(
    sheet_or_doc: Sheet | ParsedDocument | Sequence[Sheet],
    *,
    sheet: str | int | None = None,
    where: list[dict[str, Any]] | None = None,
    date_from: str | None = None,
    date_to: str | None = None,
    group_by: list[str] | None = None,
    aggregate: dict[str, Any] | None = None,
    limit: int = 50,
) -> SheetQueryResult:
    if isinstance(sheet_or_doc, ParsedDocument):
        sheets = list(sheet_or_doc.sheets)
    elif isinstance(sheet_or_doc, Sheet):
        sheets = [sheet_or_doc]
    else:
        sheets = list(sheet_or_doc)

    if not sheets:
        raise ValueError("조회할 시트가 없습니다")
    sh = _pick_sheet(sheets, sheet)
    eff_limit = max(0, min(limit, ROWS_MAX))

    cols = [c.name for c in sh.columns]
    dates = [c.name for c in sh.columns if c.type == "date" or DATE_NAME.search(c.name)]
    conds = [(_col(cols, w["column"]), w.get("op") or "eq", w.get("value")) for w in where or []]
    if bad := [op for _, op, _ in conds if op not in OPS]:
        raise ValueError(f"op 는 {'·'.join(OPS)} 중 하나입니다 (받은 값: {bad[0]!r})")
    if any(
        op == "between" and not (isinstance(v, list) and len(v) == 2 and (p := _pair(*v)) and p[0] <= p[1])
        for _, op, v in conds
    ):
        raise ValueError("between 의 value 는 [작은 값, 큰 값] (수 둘 또는 날짜 둘) 입니다")

    gcols = [_gcol(cols, dates, g) for g in group_by or []]
    agg = aggregate or {}
    scols = list(dict.fromkeys(_col(cols, c) for c in agg.get("sum") or []))
    dfrom = _ymd(date_from, "date_from") if date_from else None
    dto = _ymd(date_to, "date_to") if date_to else None
    if (dfrom or dto) and not dates:
        raise ValueError(f"날짜 열(일시·일자·날짜)을 찾지 못했습니다. 열 목록: {cols}")

    matched = []
    groups: dict[tuple, dict[str, Any]] = {}
    skipped = dict.fromkeys(scols, 0)

    for r in sh.rows:
        cells = r.cells
        if dfrom or dto:
            day = _day(cells.get(dates[0]))
            if not day or (dfrom and day < dfrom) or (dto and day > dto):
                continue
        if not all(_test(cells.get(c), op, v) for c, op, v in conds):
            continue
        matched.append(r)
        key = tuple(_bucket(cells.get(c), b) for c, b in gcols)
        acc = groups.setdefault(key, {"count": 0, "sum": dict.fromkeys(scols)})
        acc["count"] += 1
        for c in scols:
            if (x := _num(cells.get(c))) is not None:
                acc["sum"][c] = (acc["sum"][c] or 0) + x
            elif cells.get(c) not in (None, "", "-"):
                skipped[c] += 1

    if any(b for _, b in gcols):
        order = sorted(groups.items(), key=lambda x: tuple(map(_order, x[0])))
    elif scols:
        order = sorted(groups.items(), key=lambda x: (x[1]["sum"][scols[0]] is None, -(x[1]["sum"][scols[0]] or 0)))
    else:
        order = sorted(groups.items(), key=lambda x: -x[1]["count"])

    group_rows = (
        [
            {
                **dict(zip(group_by or [], g)),
                "count": a["count"],
                **{f"sum({c})": v if v is None else _round(v) for c, v in a["sum"].items()},
            }
            for g, a in order
        ]
        if (gcols or agg)
        else []
    )

    units = {c.name: c.unit for c in sh.columns if c.name in scols and c.unit}
    skip = {c: n for c, n in skipped.items() if n}
    return SheetQueryResult(
        sheet=sh.name,
        sheets=[s.name for s in sheets],
        columns=cols,
        matched=len(matched),
        groups=group_rows[:GROUPS_MAX],
        groups_total=len(group_rows),
        units=units,
        skipped=skip,
        results=[{"sheet": sh.name, "row_no": r.row_no, "cells": r.cells} for r in matched[:eff_limit]],
        truncated=len(matched) > eff_limit,
    )


def _pick_sheet(sheets: list[Sheet], sheet: str | int | None) -> Sheet:
    if sheet in (None, ""):
        return sheets[0]
    s = str(sheet)
    no = int(s) if s.strip().isdigit() else None
    rank = lambda x: (x.name != s, _key(x.name) != _key(s), x.sheet_no != no)
    best = min(sheets, key=rank)
    if all(rank(best)):
        raise ValueError(f"시트 '{s}' 가 없습니다. 시트: {[x.name for x in sheets]}")
    return best


def _key(s, chars: str = r"[\s()\[\]·.,\-_/]+") -> str:
    return re.sub(chars, "", "" if s is None else str(s)).lower()


def _col(cols: list[str], name: str) -> str:
    k = _key(name)
    keys = [_key(c) for c in cols]
    if k in keys:
        return cols[keys.index(k)]
    hits = [c for c, ck in zip(cols, keys) if k and (k in ck or ck in k)]
    if len(hits) == 1:
        return hits[0]
    if hits:
        raise ValueError(f"열 '{name}' 이 여러 열에 맞습니다: {hits}. 정확한 열 이름을 쓰세요")
    raise ValueError(f"열 '{name}' 이 없습니다. 열 목록: {cols}")


def _gcol(cols: list[str], dates: list[str], spec: str) -> tuple[str, str | None]:
    if _key(spec) in [_key(c) for c in cols]:
        return _col(cols, spec), None
    name, _, b = spec.partition(":")
    b = b.strip().lower() or None
    if b and b not in ("year", "month"):
        raise ValueError(f"group_by '{spec}': ':' 뒤에는 year·month 만 씁니다")
    vb = VIRTUAL.get(_key(name))
    if _key(name) not in [_key(c) for c in cols] and vb and dates:
        return dates[0], b or vb
    c = _col(cols, name)
    if b and c not in dates:
        raise ValueError(f"group_by '{spec}': '{c}' 는 날짜 열이 아닙니다. 날짜 열: {dates}")
    return c, b


def _num(v) -> int | float | None:
    if isinstance(v, bool):
        return None
    if isinstance(v, int):
        return v
    if isinstance(v, float):
        return v if math.isfinite(v) else None
    s = str(v or "").strip()
    if not NUM.fullmatch(s):
        return None
    s = s.replace(",", "")
    return float(s) if "." in s else int(s)


def _round(x: int | float):
    return x if isinstance(x, int) else int(x) if x.is_integer() else round(x, 3)


def _day(v) -> str | None:
    m = DAY.fullmatch("" if v is None else str(v))
    if not m or (not m[2] and len(m[3] + m[4]) != 4):
        return None
    try:
        return date(int(m[1]), int(m[3]), int(m[4])).strftime("%Y%m%d")
    except ValueError:
        return None


def _ymd(v, key: str) -> str:
    d = _day(v)
    if not d:
        raise ValueError(f"{key} 는 YYYY-MM-DD 또는 YYYYMMDD 입니다 (받은 값: {v!r})")
    return d


def _bucket(v, b: str | None):
    if not b:
        return v
    d = _day(v)
    if not d:
        return NO_DATE
    return d[:4] if b == "year" else f"{d[:4]}-{d[4:6]}"


def _order(k) -> tuple:
    n = _num(k)
    return k is None or k == NO_DATE, n is None, n or 0, str(k)


def _pair(a, b) -> tuple | None:
    if (x := _num(a)) is not None and (y := _num(b)) is not None:
        return x, y
    if (x := _day(a)) and (y := _day(b)):
        return x, y
    return None


def _test(val, op: str, want) -> bool:
    if op == "contains":
        return _key(want, r"\s+") in _key(val, r"\s+")
    if op in ("eq", "ne"):
        p = _pair(val, want)
        same = p[0] == p[1] if p else _key(val, r"\s+") == _key(want, r"\s+")
        return same if op == "eq" else not same
    if op == "between":
        return _test(val, "gte", want[0]) and _test(val, "lte", want[1])
    p = _pair(val, want)
    return bool(p) and (p[0] >= p[1] if op == "gte" else p[0] <= p[1])
