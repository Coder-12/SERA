# SERA — Research Agent

[![CI (main)](https://github.com/Coder-12/SERA/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/Coder-12/SERA/actions/workflows/ci.yml)

SERA currently implements a Python research-paper ingestion pipeline: retrieve arXiv papers, download and parse PDFs, split text into token-sized chunks, and store embeddings with paper metadata.
Its command-line scripts ingest a search query or a paper ID. They support a JSON-backed vector store or Chroma, with SQLite for metadata.

The research agent is the planned system, not a capability of the current ingestion implementation. The repaired ingestion foundation has a verified five-paper benchmark; the evaluation corpus and agent are not yet built.

## Project status

Built means implementation exists, not that production reliability or performance has been established. Measured identifies a bounded workload with recorded results; it does not imply production readiness.

| Capability | Status | Current scope |
| --- | --- | --- |
| arXiv retrieval, PDF downloading, parsing and chunking | Built | Async retrieval with retries; streaming downloads with header and size checks; page extraction and token overlap |
| Ingestion orchestration | Built | Single-process asyncio, dependency injection, bounded concurrency per stage and per-paper failure results |
| Vector adapters and SQLite metadata | Built | Chroma and JSON adapters; SQLite WAL, foreign keys and explicit per-operation transactions |
| API health endpoint | Built | FastAPI `/health` only; not a research endpoint |
| Corpus integrity and embedding reliability | Built | F1 stores new chunk text. F2 recovers pending ingestion. F3 rejects failed or malformed embeddings. F4 removes the obsolete OpenAI embedding backend. F5 enforces collection embedding manifests. Historical vectors have unknown provenance. |
| Global arXiv rate limiter | Built | Metadata and arXiv PDF requests share one active attempt and a minimum three-second start interval |
| Ingestion benchmark | Measured | 5/5 verified papers, 300 vectors, 10.136 papers/min in one sequential Apple M1 workload; see [benchmark results and limits](docs/benchmarks.md) |
| Research query path and LLM orchestration | Planned | Evidence retrieval, planner, code executor, critic, synthesis and checkpoint/resume |
| Memory, on-demand ingestion and sandboxed code execution | Planned | Agent-level tools and isolated memory |
| Evaluation, observability, optimization and deployment | Planned | Calibrated evaluation, fault-tolerance testing and measured results |
| Reflection / self-improvement | Planned | Requires a controlled cold-versus-warm evaluation before any improvement claim |

### Known foundation limitations

| Finding | Current limitation |
| --- | --- |
| F1 | New ingestion stores full chunk text in SQLite, available through `MetadataDB.get_chunk(chunk_id).text`. Older preview-only rows return `None` for full text. |
| F2 | Pending ingestion is retried within the same metadata and persistent vector-store pair. Force replaces a paper's previous set. The protocol covers process interruption in the single-event-loop ingestion model. |
| F3 | Embedding failures and malformed outputs stop ingestion before vector insertion. Deterministic shim vectors require explicit test configuration. |
| F4 | The obsolete OpenAI embedding backend has been removed. Requests selecting it fail at startup. |
| F5 | New storage pairs require a matching producer, SQLite and collection manifest. Historical unbound pairs require operator review. |

Completion verifies chunk/vector links and acknowledged persistence in the configured store pair. The five specified foundation repairs and limiter are locally accepted; benchmark documentation records the measured baseline. Corpus construction remains gated by Phase 0.3 exit and the Phase 1 evaluation protocol.

## Install

From a repository checkout, using Python 3.12 (the version configured in CI):

```bash
git clone https://github.com/Coder-12/SERA.git
cd SERA
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -e .
```

If you already have a checkout, skip the clone and change-directory commands.

## Run

The installed commands can run from any directory. Inspect the CLI options without making a network request:

```bash
sera-ingest-query --help
sera-ingest-paper --help
```

The following example ingests one result using the JSON vector store. Use only disposable local data for baseline demonstrations, not a trusted corpus:

```bash
sera-ingest-query --query "state space models" --max-results 1 --adapter simple
```

The ingestion command contacts arXiv, downloads a PDF, and may download the local embedding model on first use. The shared arXiv limiter spaces applicable requests by at least three seconds and allows one active request per SERA process and event loop. Operators must coordinate traffic across their machines and processes.

The default embedding backend is local Sentence Transformers. Set `EMBED_BACKEND=shim` only for tests that need deterministic synthetic vectors. Embedding failures and malformed vectors stop ingestion before vector insertion. Future LLM provider selection is governed separately under D3. Local ingestion pins the verified MiniLM revision. Use a separate storage pair for a different embedding space, including the test shim.

## Test

CI uses Python 3.12, Black, isort, scoped Ruff and strict mypy, and a hermetic pytest selection. After installing the runtime dependencies, install the additional test dependencies and reproduce the pytest selection:

```bash
python -m pip install -r requirements-dev.txt
pytest -q \
  --ignore=tests/integration/test_full_integration_live.py \
  --ignore=tests/integration/test_integration_real_query.py \
  --ignore=tests/integration/test_retriever_arxiv.py \
  --ignore=tests/integration/test_pdf_downloader.py \
  --ignore=tests/integration/test_pdf_parser.py \
  --ignore=tests/integration/test_embedder.py \
  --ignore=tests/contract/test_vector_validation.py \
  --ignore=scripts/download_pdf_test.py
```

The broader `pytest -q` invocation can collect network- or model-dependent tests and scripts; it is not the same as the hermetic CI selection. `tests/integration/test_full_integration_live.py` makes live arXiv and PDF requests and can skip when arXiv returns no results or the PDF download fails.

The CI badge reports the remote main branch, not the result of tests in a local checkout.

## Components

| Stage | Implementation |
| --- | --- |
| Retrieval | Async arXiv Atom API client with retries in `sera/ingestion/arxiv_retriever.py` |
| Download | Streaming PDF download, size and PDF-header checks, retries, and temporary `.part` files in `sera/services/pdf_downloader.py` |
| Parsing and chunking | PyMuPDF page extraction in `sera/parsers/pdf_parser.py`; token-sized overlapping chunks in `sera/utils/chunker.py` |
| Embeddings | Batched Sentence Transformers and explicit test shim in `sera/embeddings/embedder.py` |
| Storage | Chroma or JSON vectors in `sera/memory/`; SQLite paper, chunk and vector-link metadata in `sera/memory/metadata_db.py` |
| Ingestion | Dependency-injected pipeline in `sera/ingestion/pipeline.py` (`IngestionPipeline`) |

The downloader starts a fresh request after an interrupted download, validates the PDF header (not a checksum), and moves the validated temporary file to its final path. This does not establish power-loss recovery for the whole ingestion pipeline.

The CLI uses dedicated persistent pairs under `data/sera-chroma/` and `data/sera-json/`. Each directory holds a metadata catalog and its matching vector store. Use one shared adapter instance per catalog within the ingestion process. An incomplete pair is rejected for operator review.

The historical shared `data/sera_metadata.db` cannot be attributed automatically to either JSON or Chroma. The current CLI leaves that catalog and historical vector paths alone. Reusing historical data requires explicit authorization for an ownership-aware migration or rebuild. See the [architecture](docs/architecture.md), [design and execution plan](docs/design_doc.md) and [MIT license](LICENSE).
