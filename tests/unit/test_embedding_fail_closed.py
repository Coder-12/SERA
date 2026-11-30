import asyncio
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from sera.embeddings import embedder as module
from sera.embeddings.embedder import Embedder, EmbedderConfig
from sera.utils import embedding_utils as legacy


@pytest.fixture
def shim_spy(monkeypatch):
    spy = Mock(wraps=Embedder._shim_embed)
    monkeypatch.setattr(Embedder, "_shim_embed", lambda self, text: spy(self, text))
    yield spy


def fake_model(monkeypatch, encoder):
    monkeypatch.setattr(module, "_HAS_ST", True)
    monkeypatch.setattr(
        module, "SentenceTransformer", Mock(return_value=SimpleNamespace(encode=encoder))
    )


def cfg(**overrides):
    return EmbedderConfig(**({"device": "cpu", "retry_backoff": 0, **overrides}))


def test_unknown_backend_is_rejected(shim_spy):
    config = cfg(backend="unrecognized")
    with pytest.raises(ValueError, match="backend"):
        Embedder(config)
    assert config.backend == "unrecognized"
    shim_spy.assert_not_called()


@pytest.mark.parametrize(
    ("backend", "flag", "message"),
    [
        ("sentence-transformers", "_HAS_ST", "Sentence Transformers"),
        ("openai", "_HAS_OPENAI", "OpenAI"),
    ],
)
def test_missing_backend_dependency_fails(monkeypatch, shim_spy, backend, flag, message):
    monkeypatch.setattr(module, flag, False)
    with pytest.raises(RuntimeError, match=message):
        Embedder(cfg(backend=backend))
    shim_spy.assert_not_called()


def test_model_load_failure_keeps_cause_and_configuration(monkeypatch, shim_spy):
    cause = OSError("inject model-load failure")
    monkeypatch.setattr(module, "_HAS_ST", True)
    monkeypatch.setattr(module, "SentenceTransformer", Mock(side_effect=cause))
    config = cfg()
    with pytest.raises(RuntimeError, match="initialize SentenceTransformer") as error:
        Embedder(config)
    assert error.value.__cause__ is cause
    assert config.backend == "sentence-transformers"
    shim_spy.assert_not_called()


@pytest.mark.parametrize(
    "field,value",
    [
        ("batch_size", 0),
        ("retry_attempts", 0),
        ("retry_attempts", True),
        ("retry_backoff", -1),
        ("retry_backoff", float("inf")),
    ],
)
def test_invalid_batch_policy_raises(monkeypatch, field, value):
    fake_model(monkeypatch, Mock())
    with pytest.raises(ValueError, match=field):
        Embedder(cfg(**{field: value}))


@pytest.mark.asyncio
@pytest.mark.parametrize("successful_first_batch", [False, True])
async def test_encoding_retries_exhaust_without_returning_partial_results(
    monkeypatch, shim_spy, successful_first_batch
):
    cause = RuntimeError("encoder unavailable")
    attempted = []

    def encode(texts, **kwargs):
        attempted.append(texts)
        if successful_first_batch and texts == ["first"]:
            return [[1.0, 0.0]]
        raise cause

    fake_model(monkeypatch, encode)
    embedder = Embedder(cfg(batch_size=1, retry_attempts=2))
    with pytest.raises(RuntimeError, match="embedding.*failed") as error:
        await embedder.embed_chunks(["first", "second"])
    assert error.value.__cause__ is cause
    assert attempted == (
        [["first"], ["second"], ["second"]] if successful_first_batch else [["first"], ["first"]]
    )
    shim_spy.assert_not_called()


@pytest.mark.asyncio
async def test_transient_retry_preserves_order_and_exact_values(monkeypatch, shim_spy):
    attempted = []
    expected = {name: [float(i), -float(i)] for i, name in enumerate(("d", "a", "c", "b", "e"), 1)}

    def encode(batch, **kwargs):
        attempted.append(tuple(batch))
        if batch == ["c", "b"] and attempted.count(("c", "b")) == 1:
            raise RuntimeError("transient failure")
        return [expected[name] for name in batch]

    fake_model(monkeypatch, encode)
    emb = Embedder(cfg(batch_size=2, retry_attempts=2))
    assert await emb.embed_chunks(expected) == list(expected.values())
    assert attempted == [("d", "a"), ("c", "b"), ("c", "b"), ("e",)]
    shim_spy.assert_not_called()


@pytest.mark.asyncio
async def test_memory_error_is_bounded_without_configuration_drift(monkeypatch, shim_spy):
    cause = MemoryError("inject OOM")
    encode = Mock(side_effect=cause)
    fake_model(monkeypatch, encode)
    emb = Embedder(cfg(batch_size=4, retry_attempts=3))
    with pytest.raises(RuntimeError, match="out of memory") as error:
        await asyncio.wait_for(emb.embed_chunks(["alpha", "beta"]), timeout=0.15)
    assert error.value.__cause__ is cause
    assert emb.cfg.batch_size == 4 and encode.call_count == 1
    shim_spy.assert_not_called()


@pytest.mark.asyncio
async def test_openai_missing_credentials_and_execution_failure(monkeypatch, shim_spy, caplog):
    secret = "fake-test-only-credential"
    cause = RuntimeError(secret)
    create = Mock(side_effect=cause)
    monkeypatch.setattr(module, "openai", SimpleNamespace(Embedding=SimpleNamespace(create=create)))
    monkeypatch.setattr(module, "_HAS_OPENAI", True)
    monkeypatch.setattr(module, "settings", SimpleNamespace(openai_api_key=None))
    with pytest.raises(RuntimeError, match="credentials"):
        Embedder(cfg(backend="openai"))
    create.assert_not_called()

    monkeypatch.setattr(module, "settings", SimpleNamespace(openai_api_key=secret))
    emb = Embedder(cfg(backend="openai", retry_attempts=2))
    with pytest.raises(RuntimeError, match="embedding.*failed") as error:
        await emb.embed_chunks(["offline"])
    assert error.value.__cause__ is cause
    assert create.call_count == 2
    assert secret not in caplog.text and secret not in str(error.value)
    shim_spy.assert_not_called()


def test_legacy_client_requires_sentence_transformers(monkeypatch):
    monkeypatch.setattr(legacy, "_ST_AVAILABLE", False)
    with pytest.raises(RuntimeError, match="Sentence Transformers"):
        legacy.EmbeddingClient()


def test_legacy_encode_failure_is_chained(monkeypatch):
    cause = RuntimeError("legacy failure")
    monkeypatch.setattr(legacy, "_ST_AVAILABLE", True)
    monkeypatch.setattr(
        legacy,
        "SentenceTransformer",
        Mock(return_value=SimpleNamespace(encode=Mock(side_effect=cause))),
    )
    with pytest.raises(RuntimeError, match="embedding.*failed") as error:
        legacy.EmbeddingClient().embed_text("offline")
    assert error.value.__cause__ is cause
