from __future__ import annotations

import shyrag
from shyrag.types import Box, ColumnInfo, Page, ParsedDocument, Sheet, SheetRow


def test_chunk_string_and_toc_path() -> None:
    md = (
        "# 1장 총칙\n\n"
        + ("서비스 이용 절차에 대한 상세 설명 문장입니다. " * 20)
        + "\n\n## 1.1 이용 요령\n\n"
        + ("배송 지연 시 고객센터로 문의해야 합니다. " * 20)
    )
    chunks = shyrag.chunk(md, target_chars=300, short_chars=50)
    assert len(chunks) >= 2
    assert chunks[0].chunk_no == 1
    assert chunks[0].toc_path == ["1장 총칙"]
    assert any("1.1 이용 요령" in c.toc_path for c in chunks)
    assert all(len(c.text_hash) == 64 for c in chunks)


def test_chunk_cross_page_table_merge_and_boxes() -> None:
    p1 = Page(
        page=1,
        markdown="# 현황\n\n| 구분 | 값 |\n|---|---|\n| 항목1 | 100 |",
        boxes=[
            Box(1, "현황", 0.1, 0.1, 0.3, 0.15, "title", "rhwp"),
            Box(2, "항목1 100", 0.1, 0.2, 0.5, 0.25, "table", "rhwp"),
        ],
    )
    p2 = Page(
        page=2,
        markdown="| 항목2 | 200 |\n| 항목3 | 300 |",
        boxes=[
            Box(1, "항목2 200", 0.1, 0.1, 0.5, 0.15, "table", "rhwp"),
            Box(2, "항목3 300", 0.1, 0.2, 0.5, 0.25, "table", "rhwp"),
        ],
    )
    chunks = shyrag.chunk([p1, p2])
    assert len(chunks) == 1
    c = chunks[0]
    assert c.page_start == 1
    assert c.page_end == 2
    assert c.box_start == 1
    assert c.box_end == 2
    assert "| 항목1 | 100 |" in c.text
    assert "| 항목3 | 300 |" in c.text


def test_chunk_large_table_splits_with_repeated_header() -> None:
    rows = ["| 항목 | 내용 |", "|---|---|"] + [f"| 행{i:03d} | {'데이터설명' * 20} |" for i in range(80)]
    md = "\n".join(rows)
    chunks = shyrag.chunk(md, target_chars=1500, max_chars=2500)
    assert len(chunks) >= 3
    for c in chunks:
        assert len(c.text) <= 2500
        assert "| 항목 | 내용 |" in c.text


def test_chunk_excel_sheet_summary() -> None:
    sheet = Sheet(
        sheet_no=1,
        name="매출집계",
        columns=[ColumnInfo("지역", "text"), ColumnInfo("매출액", "number", "천원")],
        rows=[SheetRow(2, {"지역": "서울", "매출액": 100}, "지역 서울 | 매출액 100")],
        row_count=1,
    )
    doc = ParsedDocument(format="excel", sheets=[sheet])
    chunks = shyrag.chunk(doc)
    assert len(chunks) == 1
    assert chunks[0].kind == "sheet_summary"
    assert "시트: 매출집계" in chunks[0].text
    assert "매출액(number, 천원)" in chunks[0].text
