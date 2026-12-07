# `shyrag`

고정된 도구·모델 스택을 기반으로 동작하는 초경량 Python RAG 라이브러리 + 내장 Docker Compose 런타임입니다.

## 사용하는 도구와 모델 (고정)

| 구분 | 실행 위치 | 도구 / 모델 | 고정 포트 |
|---|---|---|---|
| PDF 파서·렌더링 | 호스트 (Python) | `pypdfium2` + `pillow` | - |
| Excel 파싱·조회 | 호스트 (Python) | `openpyxl`, `xlrd` | - |
| 청킹·정렬·검증 | 호스트 (Python) | 순수 Python | - |
| HWP / Word 도구 | Docker (`doc-tools`) | `rhwp 0.9.1` + `kordoc 4.24.1` + `LibreOffice` | `8005` |
| 임베딩 | Docker (`vllm-embed`) | `nlpai-lab/KURE-v3` (2048차원, vLLM `v0.32.0`) | `8002` |
| 리랭킹 | Docker (`vllm-rerank`) | `nlpai-lab/KURE-Reranker-nano` (vLLM `v0.32.0`) | `8003` |
| PDF OCR | Docker (`vllm-parse`) | `nvidia/Nemotron-3.5-Parse` (vLLM `v0.26.0`+) | `8004` |

> `doc-tools`는 로컬 바이너리 폴백 없이 **Docker 컨테이너 전용**으로 동작해 OS·버전 차이로 인한 오류를 방지합니다.

## 설치

```bash
pip install shyrag
```

로컬 편집 설치:

```bash
uv pip install -e .
```

## 빠른 시작

### 1. Docker 서비스 기동

전체 서비스(`doc-tools` + 임베딩 + 리랭커 + OCR)를 한 번에 기동합니다. 이미 해당 포트에 떠 있는 서비스는 자동 재사용하며, GPU VRAM에 맞춰 메모리 비율을 자동 보정합니다.

```python
import shyrag

shyrag.compose.up("all")
```

GPU가 없거나 모델 서버가 이미 따로 떠 있다면 `doc-tools`만 기동할 수 있고, 로컬 모델 디렉터리가 이미 있다면 `models_dir`로 지정할 수 있습니다.

```python
shyrag.compose.up("tools")
shyrag.compose.up("all", models_dir="/path/to/models")
```

CLI 명령어:

```bash
shyrag up
shyrag up --services tools
shyrag status
shyrag doctor
shyrag logs vllm-parse -f
shyrag down
```

### 2. 파싱 → 청킹 → 임베딩 → 리랭크 / 시트 조회

```python
import shyrag

parsed = shyrag.parse("report.pdf")
chunks = shyrag.chunk(parsed)
embedded = shyrag.embed(chunks)

q_vec = shyrag.embed_query("문서 검색 절차")
ranked = shyrag.rerank("문서 검색 절차", chunks, top_k=5)

excel_doc = shyrag.parse("sales.xlsx")
sheet_res = shyrag.query_sheet(
    excel_doc.sheets[0],
    where=[{"column": "지역", "op": "eq", "value": "서울"}],
    group_by=["거래일시:month"],
    aggregate={"count": True, "sum": ["매출액"]},
)
```

### 3. 원본 보기 PNG 저장이 필요한 2단계 호출 (중복 렌더링 방지)

```python
from shyrag import pdf, hwp, word

r_pdf = pdf.render("report.pdf", out_dir="./out/doc1")
parsed_pdf = pdf.parse("report.pdf", mode="hybrid", images_dir=r_pdf.out_dir)

r_hwp = hwp.render("plan.hwp", out_dir="./out/doc2")
parsed_hwp = hwp.parse("plan.hwp", layout_dir=r_hwp.layout_dir)

r_word = word.render("guide.docx", out_dir="./out/doc3")
parsed_word = word.parse("guide.docx", pdf_path=r_word.pdf_path)
```

### 4. 커스텀 / 원격 서버 설정 주입

```python
from shyrag import RagConfig, RagClient

cfg = RagConfig(
    embed_url="http://rag-host.example:8002",
    rerank_url="http://rag-host.example:8003",
    ocr_url="http://rag-host.example:8004/v1",
    tools_url="http://rag-host.example:8005",
)

client = RagClient(cfg)
parsed = client.parse("plan.hwp")
```

환경변수(`SHYRAG_EMBED_URL` 등)에서 읽으려면 `RagConfig.from_env()`를 사용합니다.

## 테스트

```bash
uv sync
uv run pytest
```
