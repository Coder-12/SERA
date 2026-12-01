# SERA — Architecture

This document separates the implemented ingestion baseline from the approved research-agent target. The governing specification is [Design Document & Execution Plan v3.0](design_doc.md), particularly §§3–6 and §13. The diagram below is the approved target, not a claim that its planned components already exist.

## Current implementation

```text
CLI (query or paper ID)
    → arXiv retrieval / paper metadata
    → PDF download → page parsing → token chunking → embeddings
    → vector adapter (Chroma or JSON) and SQLite metadata / vector links
```

The ingestion pipeline is dependency-injected and uses single-process asyncio with bounded download, parse and embedding concurrency. The FastAPI application exposes a health endpoint; its LangGraph initialization is a placeholder, not a working research graph.

| Area | Current source | Status at baseline |
| --- | --- | --- |
| arXiv retrieval | `sera/ingestion/arxiv_retriever.py` | Search and metadata lookup share network admission with arXiv PDF requests |
| PDF download, parse, chunk | `sera/services/pdf_downloader.py`, `sera/parsers/pdf_parser.py`, `sera/utils/chunker.py` | Implemented |
| Ingestion and embeddings | `sera/ingestion/pipeline.py`, `sera/embeddings/embedder.py` | Full chunk text stored in SQLite for new ingestion. Embedding failures stop ingestion before vector insertion. Collection compatibility is enforced by the embedding manifest. |
| Metadata and vector adapters | `sera/memory/metadata_db.py`, `sera/memory/chroma_adapter.py`, `sera/memory/simple_adapter.py` | Process-restart recovery verified with disposable JSON and local Chroma stores. Corpus integrity remains open. |
| API and orchestrator | `sera/api/api_server.py`, `sera/orchestrator/langgraph_dag.py` | Health endpoint implemented; research orchestration planned |

Metadata schema version 1 stores full text for newly ingested chunks. Legacy preview-only rows retain their previews and have unknown full text. Schema version 2 tracks pending and complete papers. Pending retries clear paper-scoped vector state before rebuilding. Sentence Transformers runs locally by default. The deterministic shim requires explicit test configuration. Embedding failures and malformed results stop ingestion before vector insertion. F4 removed the OpenAI embedding backend. D3 governs future LLM provider selection independently. See [README limitations](../README.md#known-foundation-limitations) and §13 Phase 0.3 of the design. SQLite per-operation transactions do not establish atomicity across SQLite and the vector store. Ingestion checks persistent-backend capability before writing. Completion separately checks the persisted vector and link state. The historical shared catalog requires an explicit ownership decision before migration or rebuild.

### arXiv request admission

The arXiv legacy API policy, verified on December 1, 2026, calls for at least three seconds
between requests, one connection at a time, and coordination across the operator's machines.
SERA conservatively applies the same admission rule to automated arXiv PDF requests.
The three-second interval is a legacy API requirement and SERA's engineering policy for PDFs.
[API terms and rate limits](https://info.arxiv.org/help/api/tou.html#rate-limits) ·
[Bulk access guidance](https://info.arxiv.org/help/bulk_data.html#play-nice)

One process-local limiter admits metadata search, ID lookups and their retries, together with
each PDF attempt or redirect hop whose destination is `arxiv.org` or a subdomain. It uses a
monotonic clock and serializes applicable requests until the response and connection resources
are released. Cached PDFs and PDF hops to other hosts bypass this admission rule. Retry backoff
and the existing parser and embedding concurrency remain separate. Cancellation drains the
admitted attempt and propagates to the caller. If transport cleanup fails and release cannot be
confirmed, the limiter diagnoses the failure and rejects further applicable requests in that process.
On the pinned HTTPX/httpcore transport, an unclassified error before response handoff can be
an internal close failure. The limiter blocks admission for that case as well. A successful
subsequent client close cannot confirm release of an already detached connection. Typed request
errors such as timeouts and connect failures retain their retry path when cleanup succeeds.
This classification covers the supported transport and does not verify arbitrary custom transports
or every underlying socket failure.

The supported runtime is one active asyncio event loop per SERA process. A subsequent loop can
take over after the previous one closes, with the previous start timestamp retained. Independent
processes, machines and other applications require operator coordination.

### Embedding manifests

The local SentenceTransformer loads the pinned MiniLM revision and checks the loaded artifact identity,
output dimension and Transformer → Pooling → Normalize module layout. The shim has its own synthetic
identity and algorithm version. Both use L2 normalization. The immutable producer manifest records
backend, model, artifact revision, dimension and normalization. JSON and Chroma each retain their own
collection binding, and insert and search require an exact match and a valid input vector batch.

SQLite schema version 3 adds a singleton binding for each dedicated ingestion catalog. Schema migration
preserves records and leaves historical provenance unknown. Pair initialization checks that its directory
is fresh, persists the vector-side binding, commits the SQLite schema and binding together, and verifies
agreement before returning either store. A process interruption that leaves only one side or an unbound
catalog requires operator review. If both sides are already durably bound and agree, reopening is safe.
Deleting all vectors and force replacement keep the binding. Existing unbound or incompatible pairs require
a separate, approved migration or rebuild.

This is a single-writer process-restart protocol. The declared producer manifest is enforced at the
application boundary. It does not authenticate arbitrary vectors supplied by in-process callers or
guarantee atomicity across storage engines.

## Approved target architecture

The following legend and component diagram are reproduced from design v3.0 §5.1. The labels refer to the approved pre-build baseline: `[B]` for existing functionality (not necessarily an exposed agent tool), `[R]` for existing functionality needing repair, and `[N]` for new functionality.

`[B]` = built today · `[R]` = built, needs a Phase 0 repair · `[N]` = new

```
┌────────────────────────────────────────────────────────────────┐
│  CLIENT: CLI · REST · SSE                                        │
└──────────────────────────────┬─────────────────────────────────┘
                               │
┌──────────────────────────────▼─────────────────────────────────┐
│  API (FastAPI)                                   [B health][N]   │
│  POST /research → run_id · GET /runs/{id} · GET /runs/{id}/events│
│  POST /runs/{id}/resume                                          │
└──────────────────────────────┬─────────────────────────────────┘
                               │
┌──────────────────────────────▼─────────────────────────────────┐
│  ORCHESTRATOR (LangGraph)                                  [N]  │
│                                                                  │
│   PLANNER ──▶ EXECUTOR ──▶ CRITIC ──▶ MEMORY WRITE ──▶ (loop)   │
│   (LLM)       (code)       (rules+LLM)                           │
│      ▲                       │ replan                            │
│      └───────────────────────┘                                   │
│                    ──▶ SYNTHESIZER (LLM) ──▶ FINAL CHECK         │
│                                                                  │
│   AgentState checkpointed after every node                       │
└───────┬─────────────────────┬─────────────────────┬────────────┘
        │                     │                     │
┌───────▼────────┐  ┌─────────▼──────────┐  ┌───────▼───────────┐
│ MEMORY         │  │ TOOLS              │  │ LLM GATEWAY   [N] │
│ context    [N] │  │ corpus_search  [N] │  │ role→model map    │
│ episodic   [N] │  │ arxiv_search   [B] │  │ structured output │
│ semantic   [N] │  │ ingest_paper   [R] │  │ retries/timeouts  │
│ corpus     [R] │  │ code_exec      [N] │  │ prompt caching    │
└───────┬────────┘  └─────────┬──────────┘  │ cost ledger       │
        │                     │             └───────┬───────────┘
        │       ┌─────────────▼─────────────┐       │
        │       │ INGESTION PIPELINE    [R] │       │
        │       │ retrieve→download→parse→  │       │
        │       │ chunk→embed→store→link    │       │
        │       └───────────────────────────┘       │
┌───────▼───────────────────────────────────────────▼────────────┐
│  OBSERVABILITY (runs.db: runs · node_events · tool_calls ·     │
│  critic_scores · llm_calls) + static dashboard             [N] │
└──────────────────────────────────────────────────────────────────┘
```

## Architecture boundaries

The planned agent uses an LLM planner, a code executor, a rules-first critic with LLM escalation, memory writes, synthesis and final checks. A reflector is reserved for Milestone 4. These are target roles, not implemented agents.

The target separates corpus and episodic vector collections, semantic memory, run traces, checkpoints and the committed corpus manifest as specified in §5.2. These target paths and schemas are not claims about the current storage layout.

Phase 0.3 must exit before agent-layer implementation. Follow the phase order, contracts and evaluation gates in the approved design. The former sketches' alternative vector backend, multi-agent layout, monitoring stack and interactive UI are not commitments of v3.0; the approved scope uses the diagram above and its specified observability. Multi-node execution and a chat UI are non-goals (§3.3).

The term self-improvement is conditional on the measured Milestone 4 result, not on the presence of a reflection component.
