# SERA ingestion benchmark

**Measured baseline — one genuine live sequential run, 2026-12-01; independent result verification passed.**

## Frozen primary workload

| Order | Exact arXiv identity | Paper |
| --- | --- | --- |
| 1 | `1706.03762v1` | Attention Is All You Need |
| 2 | `1810.04805v1` | BERT |
| 3 | `1905.11946v1` | Sentence-BERT |
| 4 | `2005.14165v1` | Language Models are Few-Shot Learners |
| 5 | `2312.00752v1` | Mamba |

These related ML papers cover several publication years and document formats. This is a small
illustrative workload. It does not establish a population-level latency tail or predict throughput
for parallel ingestion. Exact metadata versions must match. Each PDF is requested using its
versioned arXiv URL and the published local bytes are hashed. The downloader retains normal redirect
handling. No independent validation of the redirected document's version is performed.

## Execution profile

Use one process, one asyncio event loop and one sequential paper workload. Open a fresh SQLite/local
Chroma pair and an empty PDF directory under a new scratch run directory. Ingest with `force=False`.
Use genuine Sentence Transformers MiniLM at revision
`1110a243fdf4706b3f48f1d95db1a4f5529b4d41`, 384 dimensions, L2 normalization, batch size 32
and automatic device selection. Record the actual device and the loaded model's sequence limit.
MiniLM's own tokenizer truncates according to that limit. Chunk size 512 refers to `cl100k_base`
tokens and does not imply 512 MiniLM input tokens.

Use genuine, verified local `cl100k_base` with strict failure on tokenization errors. The chunker
uses 512-token windows, overlap 50, page-break separators and the existing 150-character minimum.
PyMuPDF attempts text extraction from every page, normalizes whitespace and performs no OCR.
Post-run verification checks the parsed page count against the actual PDF page count.

Use the accepted shared arXiv limiter. Metadata uses `https://export.arxiv.org/api/query` with
one attempt and 25-second HTTPX timeouts. PDFs use `https://arxiv.org/pdf/<versioned-id>` with
one attempt, a 25 MiB file limit, 60-second HTTPX timeouts and HTTPX's pinned 20-redirect limit.
The launch specification also requires the existing arXiv-only egress guard. Stop after the first
failed or skipped paper, or before starting another paper once workload elapsed time reaches
600 seconds. Per-operation timeouts, streaming network requests, local inference and shielded
cleanup prevent treating 600 seconds as a hard wall-clock deadline.

## Measurement boundaries

All measurements use `perf_counter_ns`. Metadata includes admission and network waits through
validated identity. Download includes its semaphore, limiter, allowed redirect hops and PDF
publication. Parse includes its semaphore and extraction. Chunk includes tokenization and
windowing. Embedding includes its semaphore, backend batches/retries and pipeline vector
validation. Storage sums the separate preflight/reservation/cleanup, chunk-record reservation and
vector insertion/linkage/persistence/completion intervals. Small amounts of preparation or error
handling between transitions are included in the active stage. End-to-end includes metadata and
ingestion return, including overhead between measured stages.

Initialization includes preflight and model/store setup. Workload elapsed time spans all attempted
papers and workload control. Verification starts after workload, includes PDF hashing and a fresh
process reopening SQLite and Chroma, and ends before final report serialization. Stage and total
durations have different boundaries and are not required to sum. Missing stages are omitted.

## Measured results

The single recorded run completed all five papers. The execution receipt records 10:47:14–10:47:53 UTC on 2026-12-01 and exit code 0. No repeat run was used.

**10.136 verified papers/minute** (5 newly completed papers / 29.596102 s workload).

| Outcome | Count |
| --- | ---: |
| Requested | 5 |
| Attempted | 5 |
| Successful | 5 |
| Verified | 5 |
| Failed | 0 |
| Skipped | 0 |
| Not attempted | 0 |

| Interval | Seconds |
| --- | ---: |
| Initialization | 6.686960 |
| Workload | 29.596102 |
| Verification | 1.849744 |
| Sum of measured intervals | 38.132806 |

Workload throughput excludes initialization and post-run verification. The sum of measured intervals is not an independently timed process wall-clock duration.

### Hardware and software

Apple M1 MacBook Air, 8 logical CPUs, 16 GiB RAM, macOS 26.1 arm64, Python 3.12.12; actual model device `mps:0`. The model sequence limit was 256 tokens. Model, tokenizer, batching, chunking and fresh storage settings match the execution profile above.

| Package | Version |
| --- | --- |
| chromadb | 1.1.1 |
| httpx | 0.28.1 |
| httpcore | 1.0.9 |
| pymupdf | 1.26.6 |
| tiktoken | 0.9.0 |
| sentence-transformers | 5.1.2 |
| transformers | 4.57.6 |
| torch | 2.9.1 |
| numpy | 1.26.4 |

### Per-stage latency (ms)

| Stage | Samples | p50 | p95 |
| --- | ---: | ---: | ---: |
| metadata | 5 | 2008.082 | 2138.113 |
| download | 5 | 2628.930 | 4668.372 |
| parse | 5 | 137.627 | 229.975 |
| chunk | 5 | 7.587 | 22.353 |
| embed | 5 | 912.736 | 1869.780 |
| storage | 5 | 161.057 | 515.691 |
| end_to_end | 5 | 6108.587 | 7312.180 |

Nearest rank over all observed per-paper stage samples, including executed stages of failed attempts. There were no failed attempts in this run. At n=5, p95 is the sample maximum.

### Per-paper measurements

| Versioned ID | Pages | PDF bytes | Chunks | Vectors | End-to-end (s) | Verified |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| `1706.03762v1` | 15 | 2,128,686 | 20 | 20 | 4.416031 | Yes |
| `1810.04805v1` | 14 | 592,173 | 32 | 32 | 6.108587 | Yes |
| `1905.11946v1` | 10 | 921,834 | 30 | 30 | 7.312180 | Yes |
| `2005.14165v1` | 72 | 6,754,784 | 135 | 135 | 6.957237 | Yes |
| `2312.00752v1` | 37 | 1,293,868 | 83 | 83 | 4.801130 | Yes |
| Total | 148 | 11,691,345 | 300 | 300 | — | 5/5 |

| Versioned ID | Metadata (ms) | Download (ms) | Parse (ms) | Chunk (ms) | Embed (ms) | Storage (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `1706.03762v1` | 1605.898 | 1690.772 | 137.627 | 4.575 | 912.736 | 63.695 |
| `1810.04805v1` | 2036.324 | 2927.304 | 102.589 | 7.252 | 515.736 | 515.691 |
| `1905.11946v1` | 2008.082 | 4668.372 | 76.749 | 7.587 | 478.072 | 72.582 |
| `2005.14165v1` | 2138.113 | 2476.790 | 229.975 | 22.353 | 1869.780 | 218.456 |
| `2312.00752v1` | 527.763 | 2628.930 | 220.414 | 14.772 | 1246.778 | 161.057 |

| Versioned ID | Published PDF SHA-256 |
| --- | --- |
| `1706.03762v1` | `0a9bff1be3575cf9fe26a4a3d3a9175bc791ecec90de8b9deba4cff75d2b9476` |
| `1810.04805v1` | `58534a3c000cbcc60ed64e999a2d9ed839edc2d9894e4449e9d79e1118b5e5ba` |
| `1905.11946v1` | `c74eb39a6142d448dc61c7ccb9afb1170f5a0509c0a02566f523ce56893bf80f` |
| `2005.14165v1` | `f756a2d3e23c2770a3e8c4354965e98d37411c18aab91556df0c335675dec396` |
| `2312.00752v1` | `83044ebdd02276f922b6d0915a344f0c501fc7c214d1b88622c33971bb149199` |

### Persistence and provenance evidence

All five pipeline successes were verified by a fresh process reopening the persistent SQLite/Chroma pair. Independent offline read-back of a byte-identical disposable copy confirmed SQLite integrity, five complete papers, 300 nonempty full-text chunk records and 300 linked vectors, matching manifests, finite 384-dimensional L2-normalized embeddings, and PDF byte hashes/page counts. Original run files remained unchanged.

The recorded base revision is `442e9e5cd1223281be56957ee687fab4207ca348`; the benchmark was executed from its reviewed uncommitted candidate, not the base revision alone. Documentation was populated after measurement. The exact executable source is identified by the source digest below.

| Evidence identity | SHA-256 |
| --- | --- |
| Executable source digest | `3cf7b4016948781e25c0282b3cf47310330bb15724f9b3993d0ebc222621e697` |
| Ordered workload | `57bc78284f83e5ac7d7045680a05b5aba5e1572ac3d50ec81a165ce02f9b6db9` |
| Local model file manifest | `a3e8b58c22ed16e38e7f90f33dc57e46c1bc89aa04298da789fadfe2cb2304ba` |
| Local tokenizer cache | `223921b76ee99bde995b7ff738513eef100fb51d18c93597a113bcffe865b2a7` |
| Reviewed pre-measurement patch | `e3dbaaddb3b5744b25e1560083801a98cacc2144b443ef0de4c9aab9fc044661` |
| Reviewed live execution specification | `e64bd7afe2ad654327feeefd64eac0650f12e61fc112832ff7ccddcc4d56dd5d` |
| Raw results | `7ed6c9c03d6955e68b093bdb3592624b5c0158fbb7be679cb2ef0d0e1f19256a` |
| Execution log | `c4606c881f636683651cc6b114ec8f326f86db8e58285ea88cc2ea4ecf4c385d` |
| Artifact inventory | `d650161940b880b5a70e91a99bd4be1602425524ce24616b3d1a8b6e072daeb8` |
| Independent result review | `d642316c353827c71ed5dcfe9ccc9d222f4d10a99f66623690dcbc614708ce60` |

Local evidence archive: `phase-0.3-benchmark/live-attempt-v1/` in the separate execution-evidence directory. It contains the run receipt, preflight, execution log, exit code, raw/workload JSON, storage verification, derived summary and artifact inventory. Raw PDFs and persistent stores are retained in the isolated run directory; they are not committed to this repository. These identities are local audit records, not public artifact links.

### Operational scope and limitations

The recorded guard log contains 10 approved DNS resolutions (limit 28) and 10 TCP connection attempts (limit 36), with no denial. The log lacks request-start and connection-close timestamps: the accepted offline limiter regressions support its timing/serialization contract, but the live log alone does not prove those properties. The guard is Python-level, not an OS sandbox or exact HTTP request counter. The earlier launch receipt interpreted owner assent as traffic coordination confirmation before the later explicit confirmation; historical traffic across other machines was not independently verified. No second live run was launched.

This is a single sequential five-paper sample with an initially empty PDF cache, not a maximum-capacity, population-tail or comparative improvement estimate. PDF hashes attest the local bytes, not independent redirected-version provenance. Page counts and nonempty stored text do not establish semantic extraction completeness, accurate chunk-page attribution or retrieval quality. Model input truncation and lack of OCR remain. Neither production readiness nor self-improvement is established.

### Reproduction boundary

The runner is `python -m scripts.benchmark_ingest`. Inspect `--help` and use `--preflight` with a new canonical `sera-benchmark-*` path under the configured scratch directory and `--model-files` pointing to the reviewed file manifest. The measured run used the reviewed Python 3.12 environment, offline Hugging Face assets, explicit tokenizer cache, disabled telemetry and the separately installed arXiv-only egress guard. The guard and verified asset preparation are external prerequisites, not supplied by a normal repository installation. Live execution requires its own authorization, traffic coordination and fresh output directory; do not reuse the recorded run directory. The original one-attempt budget is consumed.
