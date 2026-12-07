from __future__ import annotations

from pathlib import Path
from typing import Any, BinaryIO, Literal, Mapping, Sequence

from shyrag import compose, excel, hwp, pdf, retrieval, word
from shyrag.chunking import chunk
from shyrag.compose import doctor
from shyrag.config import EMBED_PORT, OCR_PORT, RERANK_PORT, TOOLS_PORT, RagConfig, resolve_config
from shyrag.embedding import count_tokens, embed_chunks, embed_query, embed_texts, to_halfvec
from shyrag.errors import (
    ChunkError,
    ComposeError,
    EmbedError,
    ParseError,
    RagError,
    RenderError,
    RerankError,
    ToolsError,
    ValidationError,
)
from shyrag.retrieval.rerank import rerank, score_pairs
from shyrag.retrieval.sheet import query_sheet
from shyrag.types import (
    Box,
    Chunk,
    ColumnInfo,
    DoctorReport,
    EmbeddedChunk,
    FileInfo,
    Page,
    ParsedDocument,
    RenderResult,
    ServiceStatus,
    Sheet,
    SheetQueryResult,
    SheetRow,
)
from shyrag.validate import check_ext, validate_file


def validate(
    src: str | Path | BinaryIO,
    *,
    filename: str | None = None,
    config: RagConfig | None = None,
) -> FileInfo:
    return validate_file(src, filename=filename, config=config)


def render(
    src: str | Path,
    out_dir: str | Path,
    *,
    config: RagConfig | None = None,
) -> RenderResult:
    path = Path(src)
    ext = check_ext(path.name)
    if ext == "pdf":
        return pdf.render(path, out_dir, config=config)
    if ext in ("hwp", "hwpx"):
        return hwp.render(path, out_dir, config=config)
    if ext in ("doc", "docx", "rtf"):
        return word.render(path, out_dir, config=config)
    if ext in ("xls", "xlsx"):
        raise RenderError("Excel 파일은 렌더링 대상이 아닙니다 (shyrag.parse 또는 shyrag.excel.parse 를 사용하세요)")
    raise ValidationError(f"지원하지 않는 형식입니다: .{ext}")


def parse(
    src: str | Path,
    *,
    mode: Literal["text", "ocr", "hybrid"] = "hybrid",
    images_dir: str | Path | None = None,
    layout_dir: str | Path | None = None,
    pdf_path: str | Path | None = None,
    config: RagConfig | None = None,
    ocr_url: str | None = None,
) -> ParsedDocument:
    path = Path(src)
    ext = check_ext(path.name)
    if ext == "pdf":
        return pdf.parse(path, mode=mode, images_dir=images_dir, config=config, ocr_url=ocr_url)
    if ext in ("hwp", "hwpx"):
        return hwp.parse(path, layout_dir=layout_dir, config=config)
    if ext in ("doc", "docx", "rtf"):
        return word.parse(path, pdf_path=pdf_path, config=config)
    if ext in ("xls", "xlsx"):
        return excel.parse(path, config=config)
    raise ValidationError(f"지원하지 않는 형식입니다: .{ext}")


def embed(
    chunks: Sequence[Chunk],
    *,
    config: RagConfig | None = None,
    embed_url: str | None = None,
    cache: Mapping[str, list[float]] | None = None,
) -> list[EmbeddedChunk]:
    return embed_chunks(chunks, config=config, embed_url=embed_url, cache=cache)


class RagClient:
    def __init__(self, config: RagConfig | None = None) -> None:
        self.config = resolve_config(config)

    def doctor(self) -> DoctorReport:
        return compose.doctor(config=self.config)

    def validate(self, src: str | Path | BinaryIO, *, filename: str | None = None) -> FileInfo:
        return validate(src, filename=filename, config=self.config)

    def render(self, src: str | Path, out_dir: str | Path) -> RenderResult:
        return render(src, out_dir, config=self.config)

    def parse(
        self,
        src: str | Path,
        *,
        mode: Literal["text", "ocr", "hybrid"] = "hybrid",
        images_dir: str | Path | None = None,
        layout_dir: str | Path | None = None,
        pdf_path: str | Path | None = None,
    ) -> ParsedDocument:
        return parse(
            src,
            mode=mode,
            images_dir=images_dir,
            layout_dir=layout_dir,
            pdf_path=pdf_path,
            config=self.config,
        )

    def chunk(
        self,
        source: ParsedDocument | Sequence[Page] | Sequence[Sheet] | str,
        **kwargs: Any,
    ) -> list[Chunk]:
        return chunk(source, **kwargs)

    def embed(
        self,
        chunks: Sequence[Chunk],
        *,
        cache: Mapping[str, list[float]] | None = None,
    ) -> list[EmbeddedChunk]:
        return embed_chunks(chunks, config=self.config, cache=cache)

    def embed_texts(self, texts: Sequence[str]) -> list[list[float]]:
        return embed_texts(texts, config=self.config)

    def embed_query(self, text: str) -> list[float]:
        return embed_query(text, config=self.config)

    def count_tokens(self, text: str) -> int:
        return count_tokens(text, config=self.config)

    def rerank(
        self,
        query: str,
        items: Sequence[dict[str, Any] | Chunk | EmbeddedChunk],
        top_k: int = 5,
        *,
        text_key: str = "text",
    ) -> list[dict[str, Any]]:
        return rerank(query, items, top_k=top_k, text_key=text_key, config=self.config)

    def score_pairs(self, query: str, texts: Sequence[str]) -> list[float]:
        return score_pairs(query, texts, config=self.config)

    def query_sheet(
        self,
        sheet_or_doc: Sheet | ParsedDocument | Sequence[Sheet],
        **kwargs: Any,
    ) -> SheetQueryResult:
        return query_sheet(sheet_or_doc, **kwargs)


__all__ = [
    "compose",
    "pdf",
    "hwp",
    "word",
    "excel",
    "retrieval",
    "RagConfig",
    "RagClient",
    "EMBED_PORT",
    "RERANK_PORT",
    "OCR_PORT",
    "TOOLS_PORT",
    "validate",
    "render",
    "parse",
    "chunk",
    "embed",
    "embed_chunks",
    "embed_texts",
    "embed_query",
    "count_tokens",
    "to_halfvec",
    "rerank",
    "score_pairs",
    "query_sheet",
    "doctor",
    "FileInfo",
    "RenderResult",
    "Box",
    "Page",
    "ColumnInfo",
    "SheetRow",
    "Sheet",
    "ParsedDocument",
    "Chunk",
    "EmbeddedChunk",
    "SheetQueryResult",
    "ServiceStatus",
    "DoctorReport",
    "RagError",
    "ValidationError",
    "RenderError",
    "ParseError",
    "ChunkError",
    "EmbedError",
    "RerankError",
    "ToolsError",
    "ComposeError",
]
