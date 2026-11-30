from contextlib import closing
from dataclasses import FrozenInstanceError, replace

import chromadb
import pytest

from sera.embeddings.manifest import EmbeddingCompatibilityError, EmbeddingManifest
from sera.memory.chroma_adapter import ChromaAdapter
from sera.memory.simple_adapter import SimpleVectorAdapter
from sera.memory.vector_store_interface import VectorStoreError

MANIFEST = EmbeddingManifest("test", "fixture-a", "1", 3, "none")


def open_store(root, backend, manifest=MANIFEST, name="corpus"):
    if backend == "chroma":
        return ChromaAdapter(name, persist_path=root / "chroma", manifest=manifest, batch_size=1)
    return SimpleVectorAdapter(root / f"{name}.json", manifest=manifest)


def test_manifest_validated_and_immutable():
    assert EmbeddingManifest.from_json(MANIFEST.to_json()) == MANIFEST
    with pytest.raises(FrozenInstanceError):
        MANIFEST.model = "other"
    for kwargs in ({"dimension": True}, {"dimension": 0}, {"revision": ""}, {"normalization": "?"}):
        with pytest.raises(ValueError):
            replace(MANIFEST, **kwargs)
    for value in (
        None,
        "{}",
        MANIFEST.to_json() + " ",
        MANIFEST.to_json()[:-1] + ',"model":"fixture-a"}',
    ):
        with pytest.raises(EmbeddingCompatibilityError):
            EmbeddingManifest.from_json(value)


@pytest.mark.parametrize("backend", ["json", "chroma"])
def test_collection_binding_reopens_and_survives_delete_all(tmp_path, backend):
    with closing(open_store(tmp_path, backend)) as store:
        ids = store.add_documents([[1, 2, 3]], [{"tag": "original"}], manifest=MANIFEST)
        assert store.similarity_search([1, 2, 3], manifest=MANIFEST)[0].id == ids[0]
    with closing(open_store(tmp_path, backend)) as store:
        assert store.manifest == MANIFEST
        assert store.similarity_search([1, 2, 3], manifest=MANIFEST)[0].metadata == {
            "tag": "original"
        }
        store.delete_by_id(ids)
    with pytest.raises(EmbeddingCompatibilityError):
        open_store(tmp_path, backend, replace(MANIFEST, model="fixture-b"))
    with closing(open_store(tmp_path, backend)) as store:
        assert store.count() == 0
        assert store.manifest == MANIFEST


@pytest.mark.parametrize("backend", ["json", "chroma"])
@pytest.mark.parametrize(
    "change",
    [
        {"model": "fixture-b"},
        {"revision": "2"},
        {"dimension": 4},
        {"normalization": "l2"},
        {"backend": "shim"},
        None,
    ],
)
def test_incompatible_producer_fails_before_add_or_query(tmp_path, monkeypatch, backend, change):
    with closing(open_store(tmp_path, backend)) as store:
        bad = None if change is None else replace(MANIFEST, **change)
        if backend == "chroma":

            def unexpected(**kwargs):
                pytest.fail("Incompatible query reached Chroma")

            monkeypatch.setattr(store._collection, "query", unexpected)
        else:
            store.add_documents([[1, 0, 0]], [{"tag": "known"}], manifest=MANIFEST)
            monkeypatch.setattr(
                store, "_cosine", lambda *args: pytest.fail("Incompatible search scored a vector")
            )
        count = store.count()
        with pytest.raises(EmbeddingCompatibilityError):
            store.add_documents(
                [[1, 0, 0]], [{"tag": "unknown"}], **({} if bad is None else {"manifest": bad})
            )
        with pytest.raises(EmbeddingCompatibilityError):
            store.similarity_search([1, 0, 0], **({} if bad is None else {"manifest": bad}))
        assert store.count() == count


@pytest.mark.parametrize("backend", ["json", "chroma"])
@pytest.mark.parametrize("invalid", [[1, 0], [1e100, 0, 0], [1, float("nan"), 0]])
def test_entire_bad_batch_is_rejected_before_first_insert(tmp_path, backend, invalid):
    with closing(open_store(tmp_path, backend)) as store:
        with pytest.raises(VectorStoreError):
            store.add_documents([[1, 0, 0], invalid], [{"id": 1}, {"id": 2}], manifest=MANIFEST)
        assert store.count() == 0


def test_chroma_collections_keep_separate_manifests_and_metadata(tmp_path):
    second = replace(MANIFEST, model="fixture-b")
    with (
        closing(open_store(tmp_path, "chroma")) as a,
        closing(open_store(tmp_path, "chroma", second, "episodic")) as b,
    ):
        a._collection.modify(metadata={**a._collection.metadata, "custom": 42})
        a.add_documents([[1, 0, 0]], [{"tag": "a"}], manifest=MANIFEST)
        b.add_documents([[0, 1, 0]], [{"tag": "b"}], manifest=second)
    with (
        closing(open_store(tmp_path, "chroma")) as a,
        closing(open_store(tmp_path, "chroma", second, "episodic")) as b,
    ):
        assert a._collection.metadata["custom"] == 42
        assert a.similarity_search([1, 0, 0], manifest=MANIFEST)[0].metadata == {"tag": "a"}
        assert b.similarity_search([0, 1, 0], manifest=second)[0].metadata == {"tag": "b"}


@pytest.mark.parametrize("backend", ["json", "chroma"])
@pytest.mark.parametrize("malformed", [False, True])
def test_unknown_or_malformed_collection_is_never_rebound(tmp_path, backend, malformed):
    if backend == "json":
        path = tmp_path / "corpus.json"
        before = '{"vectors":[{"id":"old","vector":[0,1,2]}]' + (
            ',"embedding_manifest":"{}"}' if malformed else "}"
        )
        path.write_text(before)
    else:
        client = chromadb.PersistentClient(path=str(tmp_path / "chroma"))
        raw = client.create_collection(
            "corpus",
            metadata={"embedding_manifest": "{}"} if malformed else None,
            embedding_function=None,
        )
        raw.add(ids=["old"], embeddings=[[0, 1, 2]])
    with pytest.raises(EmbeddingCompatibilityError):
        open_store(tmp_path, backend)
    if backend == "json":
        assert path.read_text() == before
    else:
        assert raw.get()["ids"] == ["old"]
        assert raw.metadata == ({"embedding_manifest": "{}"} if malformed else None)


def test_legacy_json_store_cannot_bypass_manifest(tmp_path):
    from sera.memory.vector_store import SimpleVectorStore

    path = tmp_path / "corpus.json"
    with closing(open_store(tmp_path, "json")) as store:
        store.add_documents([[1, 0, 0]], [{"tag": "known"}], manifest=MANIFEST)
    before = path.read_bytes()
    legacy = SimpleVectorStore(str(path))
    with pytest.raises(EmbeddingCompatibilityError):
        legacy.add_document([0, 1, 0], {"tag": "unknown"})
    with pytest.raises(EmbeddingCompatibilityError):
        legacy.similarity_search([0, 1, 0])
    assert path.read_bytes() == before


def test_chroma_read_error_does_not_create_replacement(tmp_path, monkeypatch):
    from unittest.mock import Mock

    client = Mock()
    client.get_collection.side_effect = PermissionError("collection unavailable")
    monkeypatch.setattr(ChromaAdapter, "_init_client", lambda self: client)
    with pytest.raises(PermissionError):
        open_store(tmp_path, "chroma")
    client.create_collection.assert_not_called()
