from contextlib import closing
from pathlib import Path
from unittest.mock import Mock

import pytest

from sera.cli import ingest_paper, ingest_query
from sera.cli.storage import open_ingestion_storage
from sera.ingestion.arxiv_retriever import PaperMeta
from sera.memory.chroma_adapter import ChromaAdapter
from sera.memory.simple_adapter import SimpleVectorAdapter
from sera.parsers.pdf_parser import PageData
from tests.embedding_fixtures import synthetic_manifest
from tests.integration import test_full_integration_live as component
from tests.integration import test_integration_real_query as manual

PAPER = PaperMeta(
    paper_id="offline-paper",
    title="Offline fixture",
    abstract="",
    pdf_url="https://offline.example/paper.pdf",
)
TEXT = "An offline fixture for paper chunks. " * 60


class Retriever:
    def __init__(self, *args, **kwargs):
        pass

    async def fetch_metadata(self, paper_id):
        assert paper_id == PAPER.paper_id
        return PAPER

    async def search(self, *args, **kwargs):
        return [PAPER]


class Downloader:
    def __init__(self, base_dir, **kwargs):
        self.base_dir = base_dir

    async def fetch(self, paper_id, pdf_url, force=False):
        self.base_dir.mkdir(parents=True, exist_ok=True)
        path = self.base_dir / "fixture.pdf"
        path.write_bytes(b"%PDF offline")
        return path


class Parser:
    def __init__(self, **kwargs):
        pass

    async def parse(self, path):
        assert path.read_bytes() == b"%PDF offline"
        return [PageData(0, TEXT, len(TEXT), len(TEXT.split()))]


TEST_MANIFEST = synthetic_manifest(3)


class Embedder:
    manifest = TEST_MANIFEST

    def __init__(self, *args, **kwargs):
        pass

    async def embed_chunks(self, texts):
        return [[1.0, float(i), 0.0] for i, _ in enumerate(texts)]


def fake_upstream(monkeypatch, module):
    monkeypatch.setattr(module, "ArxivRetriever", Retriever)
    monkeypatch.setattr(module, "PDFDownloader", Downloader)
    monkeypatch.setattr(module, "PDFParser", Parser)
    monkeypatch.setattr(module, "Embedder", Embedder)


def paired_type(backend):
    return ChromaAdapter if backend == "chroma" else SimpleVectorAdapter


def assert_ingested(db, store):
    assert db.find_paper(PAPER.paper_id).status == "complete"
    chunks = db.get_chunks_by_paper(PAPER.paper_id)
    assert chunks and all(chunk.text and chunk.vector_id for chunk in chunks)
    assert store.paper_vectors(PAPER.paper_id) == {c.vector_id: c.chunk_id for c in chunks}


@pytest.mark.asyncio
@pytest.mark.parametrize("backend", ["chroma", "simple"])
@pytest.mark.parametrize("module", [ingest_paper, ingest_query], ids=["paper", "query"])
async def test_cli_initializes_its_pair_without_adopting_historical_stores(
    tmp_path, monkeypatch, module, backend
):
    monkeypatch.chdir(tmp_path)
    fake_upstream(monkeypatch, module)
    legacy = (
        Path("data/sera_metadata.db"),
        Path("data/simple_vectors.json"),
        Path("data/chroma/chroma.sqlite3"),
        Path("data/sera_chroma_metadata.db"),
    )
    for path in legacy:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"historical and ambiguous")
    args = ["--id", PAPER.paper_id] if module is ingest_paper else ["--query", "offline"]
    monkeypatch.setattr("sys.argv", ["sera", "--adapter", backend, *args])

    await module.main()

    db, store = open_ingestion_storage(backend, manifest=TEST_MANIFEST)
    assert isinstance(store, paired_type(backend))
    assert_ingested(db, store)
    assert all(path.read_bytes() == b"historical and ambiguous" for path in legacy)
    store.close()
    db.close()


@pytest.mark.parametrize("side", ["catalog", "vectors"])
def test_incomplete_cli_pair_is_rejected_without_initialization(tmp_path, side):
    pair = tmp_path / "sera-json"
    pair.mkdir()
    present = pair / ("metadata.db" if side == "catalog" else "vectors.json")
    present.write_bytes(b"existing unpaired data")
    with pytest.raises(RuntimeError, match="Incomplete storage pair"):
        open_ingestion_storage("simple", tmp_path, manifest=TEST_MANIFEST)
    assert list(pair.iterdir()) == [present]
    assert present.read_bytes() == b"existing unpaired data"


@pytest.mark.asyncio
@pytest.mark.parametrize("backend", ["chroma", "simple"])
async def test_manual_runner_uses_disposable_persistent_pair(tmp_path, monkeypatch, backend):
    monkeypatch.chdir(tmp_path)
    fake_upstream(monkeypatch, manual)
    original = manual._run_real_integration
    roots = []

    async def inspect(root, db, store, embedder):
        roots.append(root)
        assert db.db_path.is_relative_to(root)
        assert isinstance(store, paired_type(backend))
        await original(root, db, store, embedder)
        assert_ingested(db, store)

    monkeypatch.setattr(manual, "_run_real_integration", inspect)
    await manual.run_real_integration(backend)
    assert len(roots) == 1 and not roots[0].exists()
    assert list(tmp_path.iterdir()) == []


@pytest.mark.asyncio
@pytest.mark.parametrize("backend", ["chroma", "simple"])
async def test_live_component_initialization_and_assertions_offline(tmp_path, monkeypatch, backend):
    fake_upstream(monkeypatch, component)
    monkeypatch.setattr(component, "VSTORE", backend)
    with closing(component.storage_pair.__wrapped__(tmp_path)) as fixture:
        db, store, embedder = next(fixture)
        assert db.db_path.is_relative_to(tmp_path)
        assert isinstance(store, paired_type(backend))
        await component.test_full_end_to_end(tmp_path, (db, store, embedder))


@pytest.mark.asyncio
async def test_live_component_propagates_required_persistence_failure(tmp_path, monkeypatch):
    fake_upstream(monkeypatch, component)
    db, store = open_ingestion_storage("simple", tmp_path, manifest=TEST_MANIFEST)
    embedder = Embedder()
    store.autosave = False
    failure = Mock(side_effect=OSError("injected persistence failure"))
    monkeypatch.setattr(store, "persist", failure)
    with pytest.raises(OSError, match="injected persistence failure"):
        await component.test_full_end_to_end(tmp_path, (db, store, embedder))
    failure.assert_called_once_with()
