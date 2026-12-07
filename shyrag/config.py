from __future__ import annotations

import os
from dataclasses import dataclass

EMBED_PORT = 8002
RERANK_PORT = 8003
OCR_PORT = 8004
TOOLS_PORT = 8005


@dataclass
class RagConfig:
    embed_url: str = f"http://127.0.0.1:{EMBED_PORT}"
    rerank_url: str = f"http://127.0.0.1:{RERANK_PORT}"
    ocr_url: str = f"http://127.0.0.1:{OCR_PORT}/v1"
    tools_url: str = f"http://127.0.0.1:{TOOLS_PORT}"

    upload_max_mb: int = 1024
    unzip_max_mb: int = 1024
    max_pages: int = 10_000
    page_max_height: int = 30_000

    rhwp_procs: int = 4
    tools_timeout: int = 3600
    ocr_timeout: int = 600
    embed_timeout: int = 120
    rerank_timeout: int = 120

    @classmethod
    def from_env(cls, prefix: str = "SHYRAG_") -> RagConfig:
        defaults = cls()

        def _str(name: str, default: str) -> str:
            return os.environ.get(prefix + name, default)

        def _int(name: str, default: int) -> int:
            val = os.environ.get(prefix + name)
            return int(val) if val is not None and val.strip() else default

        return cls(
            embed_url=_str("EMBED_URL", defaults.embed_url),
            rerank_url=_str("RERANK_URL", defaults.rerank_url),
            ocr_url=_str("OCR_URL", defaults.ocr_url),
            tools_url=_str("TOOLS_URL", defaults.tools_url),
            upload_max_mb=_int("UPLOAD_MAX_MB", defaults.upload_max_mb),
            unzip_max_mb=_int("UNZIP_MAX_MB", defaults.unzip_max_mb),
            max_pages=_int("MAX_PAGES", defaults.max_pages),
            page_max_height=_int("PAGE_MAX_HEIGHT", defaults.page_max_height),
            rhwp_procs=_int("RHWP_PROCS", defaults.rhwp_procs),
            tools_timeout=_int("TOOLS_TIMEOUT", defaults.tools_timeout),
            ocr_timeout=_int("OCR_TIMEOUT", defaults.ocr_timeout),
            embed_timeout=_int("EMBED_TIMEOUT", defaults.embed_timeout),
            rerank_timeout=_int("RERANK_TIMEOUT", defaults.rerank_timeout),
        )


def resolve_config(config: RagConfig | None = None) -> RagConfig:
    return config if config is not None else RagConfig()
