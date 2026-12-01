import json
from types import SimpleNamespace

import pymupdf
import pytest

from scripts import benchmark_ingest as bench
from sera.cli.storage import open_ingestion_storage
from sera.embeddings.embedder import Embedder, EmbedderConfig
from sera.ingestion.arxiv_retriever import PaperMeta
from sera.ingestion.pipeline import IngestionPipeline, PaperIngestResult
from sera.utils import chunker as chunker_module
from sera.utils.chunker import Chunk, Chunker, PageData
from tests.embedding_fixtures import synthetic_manifest

ONE, TWO, THREE = bench.PAPERS[:3]


def paper(pid):
    return PaperMeta(
        paper_id=f"https://arxiv.org/abs/{pid}", title="Synthetic fixture", abstract=""
    )


def test_metrics_exact_counts_and_nearest_rank():
    rows = [
        {"outcome": "successful", "verified": True, "stage_ns": {"embed": 2, "storage": 2}},
        {"outcome": "successful", "verified": False, "stage_ns": {"embed": 4}},
        {"outcome": "failed", "stage_ns": {"embed": 9}},
        {"outcome": "skipped", "stage_ns": {"storage": 1}},
        {"outcome": "not_attempted", "stage_ns": {}},
    ]
    actual = bench.metrics(rows, 12 * bench.NS)
    assert actual["papers_per_minute"] == 5
    assert actual["counts"] == {
        "requested": 5,
        "attempted": 4,
        "successful": 2,
        "verified": 1,
        "failed": 1,
        "skipped": 1,
        "not_attempted": 1,
    }
    assert actual["stages"] == {
        "embed": {"n": 3, "p50_ns": 4, "p95_ns": 9},
        "storage": {"n": 2, "p50_ns": 1, "p95_ns": 2},
    }
    assert bench.metrics(rows[:1], 0)["papers_per_minute"] is None
    assert bench.metrics(rows[:1], 1)["stages"]["embed"] == {"n": 1, "p50_ns": 2, "p95_ns": 2}


@pytest.mark.parametrize(
    "ids",
    [
        [],
        [ONE, ONE],
        [ONE, ONE[:-1] + "2"],
        ["1713.00001v1"],
        ["1706.03762"],
        ["1706.03762v0"],
        ["../1706.03762v1"],
    ],
)
def test_rejects_malformed_or_duplicate_workload(ids):
    with pytest.raises(ValueError):
        bench.validate_workload(ids)
    assert bench.validate_workload(bench.PAPERS) == bench.PAPERS


def test_checks_exact_version_and_uses_versioned_pdf_url():
    assert bench.validated_metadata(paper(ONE), ONE).pdf_url == f"https://arxiv.org/pdf/{ONE}"
    for value in (None, paper(ONE[:-2]), paper(ONE[:-1] + "2")):
        with pytest.raises(ValueError):
            bench.validated_metadata(value, ONE)


def test_output_requires_new_canonical_scratch_child(tmp_path, monkeypatch):
    monkeypatch.setattr(bench.tempfile, "gettempdir", lambda: str(tmp_path))
    valid = tmp_path / "sera-benchmark-new"
    assert bench.output_path(valid) == valid and not valid.exists()
    existing = tmp_path / "sera-benchmark-existing"
    existing.mkdir()
    protected = existing / "owner.txt"
    protected.write_text("preserved")
    tainted = tmp_path / "sera-benchmark-symlink"
    tainted.symlink_to(existing)
    dangling = tmp_path / "sera-benchmark-dangling"
    dangling.symlink_to(valid)
    for path in (existing, tainted, dangling, valid / "nested", tmp_path / "other"):
        with pytest.raises(ValueError):
            bench.output_path(path)
    assert protected.read_text() == "preserved"


def test_rejects_shim_and_tokenizer_fallback(monkeypatch):
    shim = Embedder(EmbedderConfig(backend="shim"))
    with pytest.raises(RuntimeError, match="genuine pinned MiniLM"):
        bench.require_genuine(shim, SimpleNamespace(_tokenizer=None))
    monkeypatch.setattr(chunker_module, "_HAS_TIKTOKEN", False)
    with pytest.raises(RuntimeError, match="Genuine cl100k_base"):
        Chunker(strict_tokenizer=True)


def test_strict_tokenizer_does_not_silently_fallback_during_encode(monkeypatch):
    class BadTokenizer:
        def encode(self, *args, **kwargs):
            raise ValueError("synthetic tokenization failure")

    monkeypatch.setattr(chunker_module, "_HAS_TIKTOKEN", True)
    monkeypatch.setattr(chunker_module.tiktoken, "get_encoding", lambda _: BadTokenizer())
    with pytest.raises(ValueError, match="synthetic tokenization failure"):
        Chunker(strict_tokenizer=True)._encode("input")
    assert Chunker()._encode("input") == [0]


class Clock:
    def __init__(self):
        self.now = 0

    def read(self):
        return self.now

    def advance(self, elapsed):
        self.now += elapsed


@pytest.mark.asyncio
@pytest.mark.parametrize("lose_persistence", [False, True])
async def test_synthetic_benchmark_uses_pipeline_and_reopen(
    tmp_path, monkeypatch, lose_persistence
):
    clock = Clock()
    manifest = synthetic_manifest(2)
    db, store = open_ingestion_storage("chroma", tmp_path, manifest=manifest)
    pdf = tmp_path / "test.pdf"
    with pymupdf.open() as document:
        document.new_page().insert_text((50, 50), "Synthetic benchmark test only.")
        document.save(pdf)

    async def metadata(pid):
        clock.advance(1)
        return paper(pid)

    async def download(pid, url, force):
        clock.advance(3)
        assert not force
        return pdf

    async def parse(path):
        clock.advance(5)
        assert path == pdf
        return [PageData(0, "Exact fixture chunk", 19, 3)]

    async def chunk(pid, pages):
        clock.advance(7)
        assert pid == ONE
        return [
            Chunk(
                chunk_id="synthetic-chunk",
                paper_id=pid,
                chunk_index=0,
                text=pages[0].text,
                n_tokens=3,
                page_start=0,
                page_end=0,
            )
        ]

    async def embed(texts):
        clock.advance(11)
        assert texts == ["Exact fixture chunk"]
        return [[0.25, 0.50]]

    def timed(original, duration):
        def call(*args, **kwargs):
            clock.advance(duration)
            return original(*args, **kwargs)

        return call

    for obj, method, duration in (
        (db, "upsert_paper", 2),
        (db, "add_chunks", 4),
        (store, "add_documents", 6),
        (db, "mark_complete", 8),
        (store, "persist", 10),
    ):
        monkeypatch.setattr(obj, method, timed(getattr(obj, method), duration))

    pipeline = IngestionPipeline(
        retriever=SimpleNamespace(fetch_metadata=metadata),
        downloader=SimpleNamespace(fetch=download),
        parser=SimpleNamespace(parse=parse),
        chunker=SimpleNamespace(chunk=chunk),
        embedder=SimpleNamespace(manifest=manifest, embed_chunks=embed),
        vector_store=store,
        metadata_db=db,
    )

    def verify(path):
        if lose_persistence:
            second_db, second_store = open_ingestion_storage("chroma", path, manifest=manifest)
            second_store.delete_by_id(list(second_store.paper_vectors(ONE)))
            second_store.close()
            second_db.close()
        return bench.verify_in_fresh_process(path)

    raw = await bench.benchmark(
        pipeline,
        [ONE],
        tmp_path,
        {"evidence_class": "synthetic-test"},
        50,
        clock=clock.read,
        verify=verify,
    )
    assert raw["papers"][0]["stage_ns"] == {
        "metadata": 1,
        "download": 3,
        "parse": 5,
        "chunk": 7,
        "embed": 11,
        "storage": 30,
        "end_to_end": 57,
    }
    assert raw["workload_ns"] == 57 and raw["initialization_ns"] == 50
    assert raw["metrics"]["counts"]["successful"] == 1
    assert raw["metrics"]["counts"]["verified"] == int(not lose_persistence)
    assert raw["papers"][0]["pdf"]["sha256"] == bench.sha256_file(pdf)
    assert raw["papers"][0]["pages"] == raw["papers"][0]["pdf"]["page_count"] == 1
    if lose_persistence:
        assert "linkage mismatch" in raw["papers"][0]["verification_error"]
    reread = json.loads((tmp_path / "raw.json").read_text())
    assert raw == reread
    assert (tmp_path / "summary.md").read_text() == bench.render_summary(reread)
    assert "synthetic-test" in (tmp_path / "summary.md").read_text()


@pytest.mark.asyncio
@pytest.mark.parametrize("skipped", [False, True])
async def test_early_stop_keeps_failed_work_and_missing_stages(tmp_path, skipped):
    clock = Clock()

    async def metadata(pid):
        clock.advance(4)
        return paper(pid)

    async def mocked_ingestion(meta, force, timings):
        assert not force
        timings.transition("storage")
        clock.advance(6)
        timings.transition(None)
        return PaperIngestResult(
            meta.paper_id, success=skipped, skipped=skipped, message="fixture outcome"
        )

    close = SimpleNamespace(close=lambda: None)
    pipe = SimpleNamespace(
        retriever=SimpleNamespace(fetch_metadata=metadata),
        ingest_paper=mocked_ingestion,
        vector_store=close,
        metadata_db=close,
        embedder=SimpleNamespace(manifest=synthetic_manifest(2)),
    )
    raw = await bench.benchmark(
        pipe,
        [ONE, TWO, THREE],
        tmp_path,
        {"evidence_class": "synthetic-test"},
        0,
        clock=clock.read,
        verify=lambda _: {},
    )
    assert raw["workload_ns"] == 10
    assert raw["metrics"]["counts"]["attempted"] == 1
    assert raw["metrics"]["counts"]["not_attempted"] == 2
    assert raw["metrics"]["counts"]["skipped" if skipped else "failed"] == 1
    assert raw["metrics"]["papers_per_minute"] == 0
    assert set(raw["metrics"]["stages"]) == {"metadata", "storage", "end_to_end"}
    assert all(row["stage_ns"] == {} for row in raw["papers"][1:])
