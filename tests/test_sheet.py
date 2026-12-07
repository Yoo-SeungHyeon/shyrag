from __future__ import annotations

import pytest

import shyrag
from shyrag.types import ColumnInfo, ParsedDocument, Sheet, SheetRow


def _sample_doc() -> ParsedDocument:
    sheet = Sheet(
        sheet_no=1,
        name="매출내역",
        columns=[
            ColumnInfo("거래일시", "date"),
            ColumnInfo("지역", "text"),
            ColumnInfo("매출액(천원)", "number", "천원"),
        ],
        rows=[
            SheetRow(2, {"거래일시": "2025-07-17", "지역": "서울", "매출액(천원)": 12500}, ""),
            SheetRow(3, {"거래일시": "2025-07-18", "지역": "서울", "매출액(천원)": "5백만원"}, ""),
            SheetRow(4, {"거래일시": "2025-08-03", "지역": "부산", "매출액(천원)": 8000}, ""),
            SheetRow(5, {"거래일시": "2025-08-12", "지역": "서울", "매출액(천원)": 2000}, ""),
        ],
        row_count=4,
    )
    return ParsedDocument(format="excel", sheets=[sheet])


def test_query_sheet_filter_group_sum_and_units() -> None:
    doc = _sample_doc()
    res = shyrag.query_sheet(
        doc,
        where=[{"column": "지역", "op": "eq", "value": "서울"}],
        group_by=["거래일시:month"],
        aggregate={"count": True, "sum": ["매출액"]},
    )
    assert res.sheet == "매출내역"
    assert res.matched == 3
    assert res.units == {"매출액(천원)": "천원"}
    assert res.skipped == {"매출액(천원)": 1}
    assert res.groups == [
        {"거래일시:month": "2025-07", "count": 2, "sum(매출액(천원))": 12500},
        {"거래일시:month": "2025-08", "count": 1, "sum(매출액(천원))": 2000},
    ]


def test_query_sheet_date_range_between_and_virtual_group() -> None:
    doc = _sample_doc()
    res = shyrag.query_sheet(
        doc,
        date_from="2025-07-17",
        date_to="2025-08-05",
        where=[{"column": "매출액", "op": "between", "value": [5000, 15000]}],
        group_by=["월별"],
        aggregate={"count": True},
    )
    assert res.matched == 2
    assert [g["월별"] for g in res.groups] == ["2025-07", "2025-08"]

    with pytest.raises(ValueError, match="열 목록"):
        shyrag.query_sheet(doc, where=[{"column": "없는열", "op": "eq", "value": "x"}])
