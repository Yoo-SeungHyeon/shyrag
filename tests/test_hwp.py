from __future__ import annotations

import json
from pathlib import Path

import pytest

from shyrag import _tools_client, hwp


def _make_tree(lines: list[tuple[str, str, float, float, float, float]]) -> dict:
    children = []
    for kind, text, x0, y0, x1, y1 in lines:
        line_node = {
            "type": "TextLine",
            "children": [
                {"type": "TextRun", "text": text, "bbox": {"x": x0 * 100, "y": y0 * 100, "w": (x1 - x0) * 100, "h": (y1 - y0) * 100}}
            ],
        }
        if kind == "body":
            children.append(line_node)
        else:
            children.append({"type": kind, "children": [line_node]})
    return {"type": "Page", "bbox": {"w": 100, "h": 100}, "children": children}


def test_hwp_parse_table_balance_and_truncation_fallback(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    src = tmp_path / "sample.hwp"
    src.write_bytes(b"\xd0\xcf\x11\xe0dummy")

    layout = tmp_path / "layout"
    layout.mkdir()
    (layout / "0001.json").write_text(
        json.dumps(
            _make_tree(
                [
                    ("Header", "문서머리말", 0.1, 0.02, 0.4, 0.05),
                    ("body", "제1장 서비스 안내", 0.1, 0.10, 0.5, 0.14),
                    ("Cell", "항목A 값1", 0.1, 0.20, 0.6, 0.25),
                    ("body", "첫쪽누락줄입니다", 0.1, 0.80, 0.6, 0.84),
                    ("body", "쪽밖줄", 1.2, 0.10, 1.3, 0.14),
                ]
            )
        ),
        encoding="utf-8",
    )
    (layout / "0002.json").write_text(
        json.dumps(_make_tree([("Cell", "항목B 값2", 0.1, 0.20, 0.6, 0.25)])),
        encoding="utf-8",
    )
    (layout / "0003.json").write_text(
        json.dumps(
            _make_tree(
                [
                    ("Footer", "3", 0.45, 0.95, 0.55, 0.98),
                    ("body", "세번째쪽 rhwp 본문", 0.1, 0.20, 0.7, 0.25),
                ]
            )
        ),
        encoding="utf-8",
    )

    kordoc_md = "# 제1장 서비스 안내\n<table>\n<tr><td>항목A</td><td>값1</td></tr>\n<tr><td>항목B</td><td>값2</td></tr>\n</table>"
    monkeypatch.setattr(_tools_client, "hwp_kordoc", lambda path, config=None: kordoc_md)

    doc = hwp.parse(src, layout_dir=layout)
    assert doc.format == "hwp"
    assert len(doc.pages) == 3

    assert "</table>" in doc.pages[0].markdown
    assert doc.pages[1].markdown.startswith("<table>")
    assert "</table>" in doc.pages[1].markdown

    assert "세번째쪽 rhwp 본문" in doc.pages[2].markdown
    assert any("kordoc" in w for w in doc.warnings)

    assert all(b.text != "쪽밖줄" for b in doc.pages[0].boxes)
    assert any(b.block_kind == "title" for b in doc.pages[0].boxes)
    assert any(b.block_kind == "header" for b in doc.pages[0].boxes)
