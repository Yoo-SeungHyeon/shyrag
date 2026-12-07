from __future__ import annotations

from pathlib import Path

import openpyxl

from shyrag import excel


def test_excel_parse_headers_types_units_and_warnings(tmp_path: Path) -> None:
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = "매출현황"

    ws.append(["2025년 지역별 매출 현황"])
    ws.append(["거래일시", "지역", "매출액(천원)", "비고"])
    ws.append(["2025.07.17", "서울", "12,500", "정상"])
    ws.append(["2025-07-18", "부산", "8,000천원", "정상"])
    ws.append(["20250719", "대구", "5백만원", "#DIV/0!"])
    ws.append(["2025-07-20", "서울", "=SUM(C3:C4)", "수식"])

    wb.create_sheet("빈시트")

    path = tmp_path / "sales.xlsx"
    wb.save(path)

    doc = excel.parse(path)
    assert doc.format == "excel"
    assert len(doc.sheets) == 2

    sh = doc.sheets[0]
    assert sh.name == "매출현황"
    col_map = {c.name: c for c in sh.columns}
    assert col_map["거래일시"].type == "date"
    assert col_map["지역"].type == "text"
    assert col_map["매출액(천원)"].type == "number"
    assert col_map["매출액(천원)"].unit == "천원"

    assert sh.rows[0].cells["거래일시"] == "2025-07-17"
    assert sh.rows[0].cells["매출액(천원)"] == 12500
    assert sh.rows[2].cells["매출액(천원)"] == "5백만원"
    assert sh.rows[2].cells["비고"] == "#DIV/0!"

    assert any("행이 없는 시트" in w for w in doc.warnings)
    assert any("수식 값 없음" in w for w in doc.warnings)
    assert any("열 단위와 다른 칸" in w for w in doc.warnings)


def test_excel_float_precision_dash_header_and_parse_error(tmp_path: Path) -> None:
    import pytest
    from shyrag.errors import ParseError

    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = "정밀도"
    ws.append(["항목", "금액"])
    ws.append(["A", 1234567.89])
    ws.append(["B", 9876543.21])
    path = tmp_path / "float.xlsx"
    wb.save(path)

    doc = excel.parse(path)
    sh = doc.sheets[0]
    assert sh.columns[1].type == "number"
    assert sh.rows[0].cells["금액"] == 1234567.89
    assert "1234567.89" in sh.rows[0].text

    bad = tmp_path / "broken.xls"
    bad.write_bytes(b"not an xls file")
    with pytest.raises(ParseError):
        excel.parse(bad)
