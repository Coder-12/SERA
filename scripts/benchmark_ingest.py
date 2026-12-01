#!/usr/bin/env python3
"""Run the frozen sequential SERA benchmark, or check its local prerequisites."""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import math
import os
import platform
import re
import shutil
import sqlite3
import subprocess
import sys
import tempfile
import time
from contextlib import closing
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path
from urllib.parse import urlsplit

from sera.cli.storage import open_ingestion_storage
from sera.embeddings.manifest import EmbeddingManifest
from sera.embeddings.validation import validate_embeddings
from sera.ingestion.arxiv_retriever import ArxivRetriever, PaperMeta
from sera.ingestion.pipeline import IngestionPipeline, PaperTimings
from sera.memory.chroma_adapter import ChromaAdapter
from sera.parsers.pdf_parser import PDFParser
from sera.services.pdf_downloader import PDFDownloader
from sera.utils.chunker import Chunker

PAPERS = ("1706.03762v1", "1810.04805v1", "1905.11946v1", "2005.14165v1", "2312.00752v1")
MODEL = EmbeddingManifest(
    "sentence-transformers",
    "sentence-transformers/all-MiniLM-L6-v2",
    "1110a243fdf4706b3f48f1d95db1a4f5529b4d41",
    384,
    "l2",
)
MODEL_FILES_SHA256 = "a3e8b58c22ed16e38e7f90f33dc57e46c1bc89aa04298da789fadfe2cb2304ba"
TOKENIZER_FILE = "9b5ad71b2ce5302211f9c61530b329a4922fc6a4"
TOKENIZER_SHA256 = "223921b76ee99bde995b7ff738513eef100fb51d18c93597a113bcffe865b2a7"
STAGES = ("metadata", "download", "parse", "chunk", "embed", "storage", "end_to_end")
NS = 1_000_000_000
SPEC = {
    "backend": "chroma",
    "metadata_url": "https://export.arxiv.org/api/query",
    "metadata_timeout_s": 25,
    "pdf_timeout_s": 60,
    "max_attempts": 1,
    "network_backoff_s": 0,
    "max_pdf_size_mib": 25,
    "pdf_max_redirects": 20,
    "arxiv_min_start_interval_s": 3,
    "batch_size": 32,
    "embed_attempts": 3,
    "embed_retry_backoff_s": 1.0,
    "device_request": "auto",
    "tokenizer": "cl100k_base",
    "chunk_tokens": 512,
    "overlap_tokens": 50,
    "min_chunk_chars": 150,
    "max_pages": None,
    "stage_concurrency": 1,
    "paper_concurrency": 1,
    "force": False,
    "stop_before_next_paper_s": 600,
}


def validate_workload(papers):
    papers = tuple(papers)
    if (
        not papers
        or any(
            not isinstance(item, str)
            or not re.fullmatch(r"\d{2}(?:0[1-9]|1[0-2])\.[0-9]{4,5}v[1-9][0-9]*", item, re.ASCII)
            for item in papers
        )
        or len({item.split("v")[0] for item in papers}) != len(papers)
    ):
        raise ValueError("Workload must contain unique modern arXiv IDs with explicit versions")
    return papers


def validated_metadata(meta: PaperMeta | None, requested: str) -> PaperMeta:
    if meta is None:
        raise ValueError(f"No metadata returned for {requested}")
    url = urlsplit(meta.paper_id)
    if (
        url.scheme not in ("http", "https")
        or url.hostname not in ("arxiv.org", "www.arxiv.org", "export.arxiv.org")
        or url.path != f"/abs/{requested}"
        or url.query
        or url.fragment
    ):
        raise ValueError(f"Metadata identity does not match {requested}")
    return meta.model_copy(
        update={"paper_id": requested, "pdf_url": f"https://arxiv.org/pdf/{requested}"}
    )


def output_path(path: Path) -> Path:
    scratch = Path(tempfile.gettempdir()).resolve()
    if (
        path.parent != scratch
        or path.resolve() != path
        or not path.name.startswith("sera-benchmark-")
        or path.exists()
        or path.is_symlink()
    ):
        raise ValueError(
            f"Output must be a new, canonical sera-benchmark-* directory under {scratch}"
        )
    return path


def sha256_file(path: Path) -> str:
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def verify_local_assets(model_files: Path, tokenizer_cache: Path, hub_cache: Path) -> dict:
    snapshot = (
        hub_cache / "models--sentence-transformers--all-MiniLM-L6-v2" / "snapshots" / MODEL.revision
    )
    if sha256_file(model_files) != MODEL_FILES_SHA256:
        raise RuntimeError("Expected the reviewed MiniLM file manifest")
    for line in model_files.read_text().splitlines():
        digest, size, name = line.split(maxsplit=2)
        path = snapshot / name
        if path.stat().st_size != int(size) or sha256_file(path) != digest:
            raise RuntimeError(f"MiniLM asset identity mismatch for {name}")
    if sha256_file(tokenizer_cache / TOKENIZER_FILE) != TOKENIZER_SHA256:
        raise RuntimeError("Expected the reviewed genuine cl100k_base tokenizer cache")
    return {
        "model_snapshot": str(snapshot),
        "model_files_sha256": MODEL_FILES_SHA256,
        "tokenizer_file": str(tokenizer_cache / TOKENIZER_FILE),
        "tokenizer_sha256": TOKENIZER_SHA256,
    }


def require_genuine(embedder, chunker):
    import tiktoken
    from sentence_transformers import SentenceTransformer

    if embedder.manifest != MODEL or not isinstance(embedder._model, SentenceTransformer):
        raise RuntimeError("Expected the initialized genuine pinned MiniLM producer")
    if (
        not isinstance(chunker._tokenizer, tiktoken.Encoding)
        or chunker._tokenizer.name != "cl100k_base"
    ):
        raise RuntimeError("Expected the genuine cl100k_base tokenizer")


def source_identity() -> dict:
    root = Path(__file__).resolve().parents[1]

    def git(*args):
        return subprocess.check_output(["git", "--no-optional-locks", "-C", str(root), *args])

    names = git(
        "ls-files",
        "-z",
        "--cached",
        "--others",
        "--exclude-standard",
        "--",
        "sera",
        "scripts",
        "pyproject.toml",
        "requirements.txt",
    ).split(b"\0")
    digest = hashlib.sha256()
    for raw in sorted(set(names) - {b""}):
        source = root / os.fsdecode(raw)
        if source.is_symlink() or any(
            part.startswith(".env") for part in source.relative_to(root).parts
        ):
            raise ValueError("Unexpected path in benchmark source identity")
        digest.update(raw + b"\0" + sha256_file(source).encode() + b"\n")
    tracked = git(
        "diff",
        "--name-status",
        "HEAD",
        "--",
        "sera",
        "scripts",
        "pyproject.toml",
        "requirements.txt",
    )
    return {
        "git_revision": git("rev-parse", "HEAD").decode().strip(),
        "source_sha256": digest.hexdigest(),
        "tracked_source_changes": tracked.decode().splitlines(),
    }


def hardware() -> dict:
    cpu = platform.processor() or platform.machine()
    machine = platform.machine()
    ram = os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE")
    if sys.platform == "darwin":
        report = subprocess.check_output(
            ["/usr/sbin/system_profiler", "SPHardwareDataType", "-json"], timeout=10
        )
        profile = json.loads(report)["SPHardwareDataType"][0]
        cpu = profile.get("chip_type") or profile.get("cpu_type") or cpu
        machine = profile.get("machine_name") or machine
    return {
        "os": platform.platform(),
        "machine": machine,
        "cpu": cpu,
        "logical_cpus": os.cpu_count(),
        "ram_bytes": ram,
        "python": platform.python_version(),
        "disk_free_bytes": shutil.disk_usage(tempfile.gettempdir()).free,
        "packages": {
            name: version(name)
            for name in (
                "chromadb",
                "httpx",
                "httpcore",
                "pymupdf",
                "tiktoken",
                "sentence-transformers",
                "transformers",
                "torch",
                "numpy",
            )
        },
    }


def write_json(path, value):
    with path.open("x", encoding="utf-8") as file:
        json.dump(value, file, indent=2, allow_nan=False)
        file.write("\n")


def verify_store(run_dir, manifest, papers):
    pair = run_dir / "sera-chroma"
    db_file, vectors = pair / "metadata.db", pair / "vectors"
    if not db_file.is_file() or not (vectors / "chroma.sqlite3").is_file():
        raise RuntimeError("Persistent storage pair is missing")
    db, store = open_ingestion_storage("chroma", run_dir, manifest=manifest)
    outcomes = {}
    with (
        closing(db),
        closing(store),
        closing(sqlite3.connect(db_file.as_uri() + "?mode=ro", uri=True)) as sql,
    ):
        db.require_embedding_manifest(manifest)
        if not isinstance(store, ChromaAdapter) or store.manifest != manifest:
            raise RuntimeError("Reopened Chroma manifest does not match the producer")
        if sql.execute("PRAGMA foreign_key_check").fetchone():
            raise RuntimeError("Catalog foreign-key check failed")
        for item in papers:
            pid = item["paper_id"]
            if item["outcome"] != "successful":
                continue
            try:
                record = db.find_paper(pid)
                chunks = db.get_chunks_by_paper(pid)
                if record is None or record.status != "complete":
                    raise ValueError("Paper is not complete after reopen")
                if (
                    len(chunks) != item["chunks"]
                    or not chunks
                    or any(chunk.text is None or not chunk.text.strip() for chunk in chunks)
                ):
                    raise ValueError("Missing chunks or full text after reopen")
                links = {chunk.vector_id: chunk.chunk_id for chunk in chunks}
                ids = item["vector_ids"]
                if (
                    len(ids) != item["vectors"]
                    or len(set(ids)) != len(chunks)
                    or set(ids) != set(links)
                    or links != store.paper_vectors(pid)
                ):
                    raise ValueError("Chroma/SQLite vector and chunk linkage mismatch")
                dims = dict(
                    sql.execute(
                        "SELECT v.vector_id, v.dim FROM chunks c "
                        "JOIN vectors v ON c.vector_id = v.vector_id WHERE c.paper_id = ?",
                        (pid,),
                    )
                )
                if dims != dict.fromkeys(ids, manifest.dimension):
                    raise ValueError("Persisted vector dimensions do not match the manifest")
                vectors_found = store._collection.get(ids=ids, include=["embeddings"])
                if set(vectors_found["ids"]) != set(ids):
                    raise ValueError("Stored vector IDs do not match")
                rows = validate_embeddings(
                    vectors_found["embeddings"].tolist(), len(ids), manifest.dimension
                )
                if manifest.normalization == "l2" and any(
                    not math.isclose(math.hypot(*row), 1, abs_tol=1e-4) for row in rows
                ):
                    raise ValueError("Stored vector is not L2-normalized")
            except Exception as error:
                outcomes[pid] = f"{type(error).__name__}: {error}"
            else:
                outcomes[pid] = None
    return outcomes


def verify_in_fresh_process(run_dir):
    subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys; from pathlib import Path; "
            "from scripts.benchmark_ingest import verify_worker; verify_worker(Path(sys.argv[1]))",
            str(run_dir),
        ],
        cwd=Path(__file__).resolve().parents[1],
        env={**os.environ, "SERA_ARXIV_MODE": "offline"},
        check=True,
        timeout=90,
    )
    return json.loads((run_dir / "storage-verification.json").read_text())


def verify_worker(run_dir):
    snapshot = json.loads((run_dir / "workload.json").read_text())
    manifest = EmbeddingManifest.from_json(snapshot["embedding_manifest"])
    write_json(
        run_dir / "storage-verification.json", verify_store(run_dir, manifest, snapshot["papers"])
    )


def metrics(papers, workload_ns):
    counts = {
        key: sum(row["outcome"] == key for row in papers)
        for key in ("successful", "failed", "skipped", "not_attempted")
    }
    counts["requested"] = len(papers)
    counts["attempted"] = len(papers) - counts["not_attempted"]
    counts["verified"] = sum(row.get("verified", False) for row in papers)
    stages = {}
    for stage in STAGES:
        samples = sorted(row["stage_ns"][stage] for row in papers if stage in row["stage_ns"])
        if samples:
            stages[stage] = {
                "n": len(samples),
                "p50_ns": samples[math.ceil(len(samples) * 0.5) - 1],
                "p95_ns": samples[math.ceil(len(samples) * 0.95) - 1],
            }
    return {
        "counts": counts,
        "stages": stages,
        "papers_per_minute": (
            60 * NS * counts["verified"] / workload_ns if workload_ns > 0 else None
        ),
    }


def render_summary(raw):
    m = raw["metrics"]
    throughput = m["papers_per_minute"]
    throughput_text = f"{throughput:.3f}" if throughput is not None else "Unavailable"
    result = [
        "# SERA ingestion benchmark",
        "",
        f"Evidence class **{raw['evidence_class']}**",
        "",
        f"Verified papers per minute **{throughput_text}**",
        "",
        " ".join(f"{key}={value}" for key, value in m["counts"].items()),
        "",
        "| Interval | Seconds |",
        "| --- | ---: |",
    ]
    result.extend(
        f"| {key} | {raw[key + '_ns'] / NS:.6f} |"
        for key in ("initialization", "workload", "verification")
    )
    if info := raw.get("hardware"):
        result.extend(
            [
                "",
                f"Hardware: {info['machine']}, {info['cpu']}, "
                f"{info['ram_bytes'] / 1024**3:.2f} GiB RAM.",
                f"OS: {info['os']}. Python: {info['python']}.",
                f"Model device: {raw['actual_model_device']}.",
                f"Model identity: `{raw['embedding_manifest']}`.",
                f"Workload: {', '.join(raw['workload_ids'])}.",
            ]
        )
    result.extend(["", "| Stage | Samples | p50 (ms) | p95 (ms) |", "| --- | ---: | ---: | ---: |"])
    result.extend(
        f"| {stage} | {row['n']} | {row['p50_ns']/1e6:.3f} | {row['p95_ns']/1e6:.3f} |"
        for stage, row in m["stages"].items()
    )
    result.extend(
        [
            "",
            "Nearest rank over every observed per-paper stage, including failed attempts.",
            "With five samples p95 is the maximum. This is a sequential workload.",
            "",
            "## Paper outcomes",
            "",
        ]
    )
    for row in raw["papers"]:
        details = row.get("verification_error") or row.get("reason") or ""
        result.append(
            f"- {row['paper_id']} · {row['outcome']} · verified={row.get('verified', False)}"
            + (f" · {details}" if details else "")
        )
    return "\n".join(result) + "\n"


async def measure_paper(pipeline, pid, clock):
    started = clock()
    times = PaperTimings(clock=clock)
    row = {"paper_id": pid, "outcome": "failed", "stage_ns": times.stage_ns}
    try:
        times.transition("metadata")
        meta = validated_metadata(await pipeline.retriever.fetch_metadata(pid), pid)
        times.transition(None)
        row["requested_pdf_url"] = meta.pdf_url
        result = await pipeline.ingest_paper(meta, force=False, timings=times)
        row.update(chunks=result.n_chunks, vectors=result.n_vectors, vector_ids=result.vector_ids)
        if result.skipped:
            row.update(outcome="skipped", reason=result.message)
        elif result.success:
            row["outcome"] = "successful"
        else:
            row["reason"] = result.message
    except Exception as error:
        row["reason"] = f"{type(error).__name__}: {error}"
    finally:
        times.transition(None)
        times.stage_ns["end_to_end"] = clock() - started
        if times.pdf_path is not None:
            row["pdf_path"] = str(times.pdf_path)
        if times.pages is not None:
            row["pages"] = times.pages
        if row["outcome"] == "failed":
            row["failure_stage"] = times.last_stage
    return row


async def benchmark(
    pipeline,
    papers,
    run_dir,
    context,
    initialization_ns,
    *,
    clock=time.perf_counter_ns,
    verify=verify_in_fresh_process,
):
    started = clock()
    rows = []
    stop = None
    manifest = pipeline.embedder.manifest
    for pid in validate_workload(papers):
        if stop is None and clock() - started >= SPEC["stop_before_next_paper_s"] * NS:
            stop = "Workload start deadline reached"
        if stop is not None:
            rows.append(
                {"paper_id": pid, "outcome": "not_attempted", "stage_ns": {}, "reason": stop}
            )
            continue
        row = await measure_paper(pipeline, pid, clock)
        rows.append(row)
        if row["outcome"] != "successful":
            stop = f"Stopped after {row['outcome']} paper {pid}"
    workload_ns = clock() - started
    verify_started = clock()
    pipeline.vector_store.close()
    pipeline.metadata_db.close()
    for row in rows:
        if "pdf_path" in row:
            pdf = Path(row["pdf_path"])
            try:
                if not pdf.resolve().is_relative_to(run_dir.resolve()) or pdf.is_symlink():
                    raise ValueError("PDF is outside the benchmark run")
                import pymupdf

                with pymupdf.open(pdf) as document:
                    page_count = document.page_count
                row["pdf"] = {
                    "path": str(pdf.relative_to(run_dir)),
                    "size_bytes": pdf.stat().st_size,
                    "sha256": sha256_file(pdf),
                    "page_count": page_count,
                }
                if row["outcome"] == "successful" and row.get("pages") != page_count:
                    raise ValueError("Parser did not return every PDF page")
            except (OSError, ValueError, RuntimeError) as error:
                row["verification_error"] = str(error)
    raw = {
        **context,
        "initialization_ns": initialization_ns,
        "workload_ns": workload_ns,
        "embedding_manifest": manifest.to_json(),
        "papers": rows,
    }
    for row in rows:
        if row["outcome"] == "successful" and "pdf" not in row:
            row.setdefault("verification_error", "Missing verified PDF identity")
    write_json(run_dir / "workload.json", raw)
    try:
        persisted = verify(run_dir)
    except Exception as error:
        persisted = {row["paper_id"]: f"{type(error).__name__}: {error}" for row in rows}
    for row in rows:
        if row["outcome"] == "successful":
            error = row.get("verification_error") or persisted.get(
                row["paper_id"], "Missing reopen result"
            )
            row["verified"] = error is None
            if error is not None:
                row.update(verification_error=error, failure_stage="verification")
    raw["verification_ns"] = clock() - verify_started
    raw["metrics"] = metrics(rows, workload_ns)
    write_json(run_dir / "raw.json", raw)
    with (run_dir / "summary.md").open("x", encoding="utf-8") as file:
        file.write(render_summary(raw))
    return raw


def initialize(run_dir):
    from sera.embeddings.embedder import Embedder, EmbedderConfig

    embedder = Embedder(
        EmbedderConfig(
            backend=MODEL.backend,
            model_name=MODEL.model,
            device=SPEC["device_request"],
            batch_size=SPEC["batch_size"],
            retry_attempts=SPEC["embed_attempts"],
            retry_backoff=SPEC["embed_retry_backoff_s"],
        )
    )
    chunker = Chunker(
        SPEC["chunk_tokens"],
        SPEC["overlap_tokens"],
        SPEC["tokenizer"],
        SPEC["min_chunk_chars"],
        strict_tokenizer=True,
    )
    require_genuine(embedder, chunker)
    db, store = open_ingestion_storage(SPEC["backend"], run_dir, manifest=embedder.manifest)
    return IngestionPipeline(
        retriever=ArxivRetriever(
            base_url=SPEC["metadata_url"],
            timeout_seconds=SPEC["metadata_timeout_s"],
            max_retries=SPEC["max_attempts"],
            backoff_factor=SPEC["network_backoff_s"],
        ),
        downloader=PDFDownloader(
            base_dir=run_dir / "pdfs",
            timeout_seconds=SPEC["pdf_timeout_s"],
            max_size_mb=SPEC["max_pdf_size_mib"],
            max_retries=SPEC["max_attempts"],
            backoff_factor=SPEC["network_backoff_s"],
        ),
        parser=PDFParser(max_pages=SPEC["max_pages"]),
        chunker=chunker,
        embedder=embedder,
        vector_store=store,
        metadata_db=db,
        download_concurrency=SPEC["stage_concurrency"],
        parse_concurrency=SPEC["stage_concurrency"],
        embed_concurrency=SPEC["stage_concurrency"],
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--preflight", action="store_true")
    action.add_argument("--execute-live", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model-files", type=Path, required=True)
    args = parser.parse_args(argv)
    started = time.perf_counter_ns()
    run_dir = output_path(args.output)
    if (
        os.environ.get("HF_HUB_OFFLINE") != "1"
        or os.environ.get("ANONYMIZED_TELEMETRY", "").lower() != "false"
    ):
        parser.error("HF_HUB_OFFLINE=1 and ANONYMIZED_TELEMETRY=False are required")
    from huggingface_hub.constants import HF_HUB_CACHE, HF_HUB_OFFLINE

    tokenizer_cache = os.environ.get("TIKTOKEN_CACHE_DIR")
    if not tokenizer_cache or not HF_HUB_OFFLINE:
        parser.error("Explicit verified tokenizer cache and offline Hugging Face mode are required")
    if any(
        os.environ.get(key)
        for key in (
            "TRANSFORMERS_CACHE",
            "PYTORCH_TRANSFORMERS_CACHE",
            "PYTORCH_PRETRAINED_BERT_CACHE",
        )
    ):
        parser.error("Legacy Transformers cache overrides are unsupported for this benchmark")
    if args.execute_live and (
        os.environ.get("SERA_EGRESS_ACTIVE") != "1" or os.environ.get("SERA_ARXIV_MODE") != "full"
    ):
        parser.error("The accepted arXiv-only egress guard must be active for live execution")
    assets = verify_local_assets(args.model_files, Path(tokenizer_cache), Path(HF_HUB_CACHE))
    papers = validate_workload(PAPERS)
    context = {
        "workload_ids": papers,
        "workload_sha256": hashlib.sha256(
            json.dumps(papers, separators=(",", ":")).encode()
        ).hexdigest(),
        "recorded_at": datetime.now(timezone.utc).isoformat(),
        "effective_config": SPEC,
        "assets": assets,
        "source": source_identity(),
        "hardware": hardware(),
    }
    if context["hardware"]["disk_free_bytes"] < 512 * 1024**2:
        parser.error("Require at least 512 MiB free in the scratch filesystem")
    if args.preflight:
        print(json.dumps({**context, "evidence_class": "preflight-only"}, indent=2))
        return 0
    run_dir.mkdir(mode=0o700, exist_ok=False)
    pipeline = initialize(run_dir)
    context.update(
        evidence_class="live-genuine",
        actual_model_device=str(pipeline.embedder._model.device),
        model_max_sequence_length=pipeline.embedder._model.max_seq_length,
    )
    raw = asyncio.run(
        benchmark(pipeline, papers, run_dir, context, time.perf_counter_ns() - started)
    )
    return 0 if raw["metrics"]["counts"]["verified"] == len(papers) else 1


if __name__ == "__main__":
    raise SystemExit(main())
