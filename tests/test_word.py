from __future__ import annotations

import zipfile
from pathlib import Path

from shyrag import word
from tests.test_pdf import _make_simple_pdf


def _make_docx(path: Path, body_xml: str, styles_xml: str | None = None) -> Path:
    doc_xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main" '
        'xmlns:mc="http://schemas.openxmlformats.org/markup-compatibility/2006">'
        f"<w:body>{body_xml}</w:body></w:document>"
    )
    if styles_xml is None:
        styles_xml = (
            '<?xml version="1.0" encoding="UTF-8"?>'
            '<w:styles xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
            '<w:style w:styleId="H1"><w:name w:val="Heading 1"/></w:style>'
            "</w:styles>"
        )
    with zipfile.ZipFile(path, "w") as zf:
        zf.writestr("word/document.xml", doc_xml.encode("utf-8"))
        zf.writestr("word/styles.xml", styles_xml.encode("utf-8"))
    return path


def test_word_docx_xml_and_auto_numbering(tmp_path: Path) -> None:
    body_xml = (
        '<w:p><w:pPr><w:pStyle w:val="H1"/></w:pPr><w:r><w:t>System Overview</w:t></w:r></w:p>'
        '<w:p><w:r><w:t>Normal paragraph text here.</w:t></w:r></w:p>'
        '<w:p><w:r><mc:AlternateContent>'
        '<mc:Choice><w:t>ShapeText</w:t></mc:Choice>'
        '<mc:Fallback><w:t>ShapeText</w:t></mc:Fallback>'
        '</mc:AlternateContent></w:r></w:p>'
        '<w:tbl>'
        '<w:tr><w:tc><w:tcPr><w:gridSpan w:val="2"/></w:tcPr><w:p><w:r><w:t>MergedHeader</w:t></w:r></w:p></w:tc></w:tr>'
        '<w:tr><w:tc><w:p><w:r><w:t>A</w:t></w:r></w:p></w:tc><w:tc><w:p><w:r><w:t>B</w:t></w:r></w:p></w:tc></w:tr>'
        '</w:tbl>'
    )
    docx_path = _make_docx(tmp_path / "sample.docx", body_xml)
    pdf_path = _make_simple_pdf(
        tmp_path / "converted.pdf",
        [["1.1. System Overview", "Normal paragraph text here.", "MergedHeader", "A B"]],
    )

    doc = word.parse(docx_path, pdf_path=pdf_path)
    assert doc.format == "word"
    assert len(doc.pages) == 1
    assert "# 1.1. System Overview" in doc.pages[0].markdown
    assert doc.pages[0].markdown.count("ShapeText") == 1
    assert "| MergedHeader |  |" in doc.pages[0].markdown
    assert "| A | B |" in doc.pages[0].markdown


def test_word_law_heading_detection() -> None:
    blocks = [
        ("p", "전자상거래 기본법"),
        ("p", "제1장 총칙"),
        ("p", "제1조(목적) 이 법은 전자상거래 질서 확립을 목적으로 한다."),
        ("p", "제2조(정의) 용어의 정의는 다음과 같다."),
        ("p", "제3조(책무) 국가와 지자체는 책무를 진다."),
        ("p", "부칙"),
    ]
    md = "\n".join(word._markdown_lines(blocks))
    assert "# 전자상거래 기본법" in md
    assert "## 제1장 총칙" in md
    assert "#### 제1조(목적)" in md
    assert "## 부칙" in md
