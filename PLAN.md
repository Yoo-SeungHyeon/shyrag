# `shyrag` 아키텍처 개요

> **한 줄 요약**: DB·서버를 뺀 **초경량 Python 라이브러리** + 무거운 모델·문서 변환 도구는 **내장 Docker Compose**로 원클릭 실행.

---

## 1. 사용하는 도구와 모델 (고정)

| 구분 | 실행 위치 | 고정 도구 / 모델 | 포트 | 비고 |
|---|---|---|---|---|
| **PDF** | 호스트 (Python) | `pypdfium2` + `pillow` | - | 1664px 렌더링, 텍스트 레이어 추출 |
| **Excel** | 호스트 (Python) | `openpyxl`, `xlrd` | - | 시트 파싱, 인메모리 필터·집계 |
| **청킹·정렬·검증** | 호스트 (Python) | 순수 Python | - | 파일 검증, HWP/Word 줄-쪽 정렬, 청킹 |
| **HWP / Word 도구** | Docker (`doc-tools`) | `rhwp 0.9.1` + `kordoc 4.24.1` + `LibreOffice` | `8005` | CPU 전용, 한글 폰트·웹폰트 포함 |
| **임베딩** | Docker (`vllm-embed`) | `nlpai-lab/KURE-v3` (`v0.32.0`) | `8002` | GPU, 2048차원 (`passage:`/`query:`) |
| **리랭킹** | Docker (`vllm-rerank`) | `nlpai-lab/KURE-Reranker-nano` (`v0.32.0`) | `8003` | GPU, 실패 시 1차 순서 폴백 |
| **PDF OCR** | Docker (`vllm-parse`) | `nvidia/Nemotron-3.5-Parse` (`v0.26.0`+) | `8004` | GPU, 분할 판독 + 표 double pass |

- **패키지 의존성**: `pypdfium2`, `pillow`, `openpyxl`, `xlrd` 만 설치 (Docker 정의 파일은 수 KB).
- **자동 환경 맞춤 (`shyrag.compose`)**:
  - `profiles`로 필요한 것만 선택 기동 (`"tools"` / `"models"` / `"all"` / 개별 서비스).
  - `nvidia-smi`로 VRAM 감지해 GPU 메모리 비율 자동 설정 (40GB 이상 구간 기준 0.08/0.04/0.10).
  - 모델은 `models_dir` 지정 시 로컬 마운트, 미지정 시 `model-fetch`가 최초 1회 자동 다운로드.
  - 이미 해당 포트에 서버가 떠 있으면 중복 기동하지 않고 재사용.

---

## 2. 사용법

```python
import shyrag

shyrag.compose.up("all")

parsed = shyrag.parse("report.pdf")
chunks = shyrag.chunk(parsed)
embedded = shyrag.embed(chunks)

q_vec = shyrag.embed_query("문서 검색 절차")
ranked = shyrag.rerank("문서 검색 절차", chunks, top_k=5)

excel_doc = shyrag.parse("sales.xlsx")
summary = shyrag.query_sheet(
    excel_doc.sheets[0],
    where=[{"column": "지역", "op": "eq", "value": "서울"}],
    group_by=["거래일시:month"],
    aggregate={"count": True},
)

r = shyrag.pdf.render("report.pdf", out_dir="./out")
parsed_2step = shyrag.pdf.parse("report.pdf", mode="hybrid", images_dir=r.out_dir)

client = shyrag.RagClient(
    shyrag.RagConfig(
        embed_url="http://127.0.0.1:8002",
        rerank_url="http://127.0.0.1:8003",
        ocr_url="http://127.0.0.1:8004/v1",
        tools_url="http://127.0.0.1:8005",
    )
)
```

---

## 3. 폴더 구조

```text
pyproject.toml
shyrag/
├── __init__.py
├── cli.py
├── compose.py
├── config.py
├── types.py
├── errors.py
├── validate.py
├── _align.py
├── _tools_client.py
├── pdf.py
├── hwp.py
├── word.py
├── excel.py
├── chunking.py
├── embedding.py
├── retrieval/
│   ├── __init__.py
│   ├── rerank.py
│   └── sheet.py
└── docker/
    ├── compose.yaml
    └── doc-tools/
tests/
```

---

## 4. 핵심 설계 기준

- **Docker 전용 `doc-tools`**: 로컬 `rhwp`·`soffice`·`node` 폴백 없음 (로컬 버전 차이로 인한 오류 원천 차단).
- **포트 고정**: `8002`(embed) · `8003`(rerank) · `8004`(ocr) · `8005`(doc-tools).
- **Docker 제어 API**: `shyrag.compose.up()` / `down()` / `status()` + CLI `shyrag up` / `down` / `status` / `doctor`.
