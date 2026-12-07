from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any


def _serialize(obj: Any) -> Any:
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, list):
        return [_serialize(x) for x in obj]
    if isinstance(obj, dict):
        return {k: _serialize(v) for k, v in obj.items()}
    return obj


@dataclass
class FileInfo:
    filename: str
    ext: str
    size: int
    sha256: str
    doc_no: str

    def to_dict(self) -> dict[str, Any]:
        return _serialize(asdict(self))


@dataclass
class RenderResult:
    format: str
    pages: int
    out_dir: Path
    image_paths: list[Path] = field(default_factory=list)
    blank_pages: list[int] = field(default_factory=list)
    layout_dir: Path | None = None
    pdf_path: Path | None = None
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return _serialize(asdict(self))


@dataclass
class Box:
    box_no: int
    text: str
    x0: float
    y0: float
    x1: float
    y1: float
    block_kind: str
    source: str

    def to_dict(self) -> dict[str, Any]:
        return _serialize(asdict(self))


@dataclass
class Page:
    page: int
    markdown: str
    boxes: list[Box] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return _serialize(asdict(self))


@dataclass
class ColumnInfo:
    name: str
    type: str
    unit: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return _serialize(asdict(self))


@dataclass
class SheetRow:
    row_no: int
    cells: dict[str, Any]
    text: str

    def to_dict(self) -> dict[str, Any]:
        return _serialize(asdict(self))


@dataclass
class Sheet:
    sheet_no: int
    name: str
    columns: list[ColumnInfo]
    rows: list[SheetRow]
    row_count: int

    def to_dict(self) -> dict[str, Any]:
        return _serialize(asdict(self))


@dataclass
class ParsedDocument:
    format: str
    pages: list[Page] = field(default_factory=list)
    sheets: list[Sheet] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    @property
    def markdown(self) -> str:
        if self.pages:
            return "\n\n".join(p.markdown for p in self.pages if p.markdown)
        if self.sheets:
            parts = []
            for s in self.sheets:
                cols = ", ".join(c.name for c in s.columns)
                lines = [f"## {s.name}", f"열({len(s.columns)}): {cols}", *(r.text for r in s.rows)]
                parts.append("\n".join(lines))
            return "\n\n".join(parts)
        return ""

    def to_dict(self) -> dict[str, Any]:
        return _serialize(asdict(self))


@dataclass
class Chunk:
    chunk_no: int
    kind: str
    text: str
    text_hash: str
    page_start: int | None = None
    page_end: int | None = None
    box_start: int | None = None
    box_end: int | None = None
    toc_path: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return _serialize(asdict(self))


@dataclass
class EmbeddedChunk:
    chunk: Chunk
    embedding: list[float]
    model: str
    tokens: int | None = None

    def to_dict(self) -> dict[str, Any]:
        return _serialize(asdict(self))


@dataclass
class SheetQueryResult:
    sheet: str
    sheets: list[str]
    columns: list[str]
    matched: int
    groups: list[dict[str, Any]]
    groups_total: int
    units: dict[str, str]
    skipped: dict[str, int]
    results: list[dict[str, Any]]
    truncated: bool

    def to_dict(self) -> dict[str, Any]:
        return _serialize(asdict(self))


@dataclass
class ServiceStatus:
    name: str
    url: str
    container_state: str
    healthy: bool
    detail: str = ""

    def to_dict(self) -> dict[str, Any]:
        return _serialize(asdict(self))


@dataclass
class DoctorReport:
    docker_ok: bool
    docker_detail: str
    gpu_name: str | None
    gpu_vram_mb: int | None
    services: list[ServiceStatus] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return _serialize(asdict(self))
