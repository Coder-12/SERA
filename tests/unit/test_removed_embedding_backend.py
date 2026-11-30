import runpy
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from sera.embeddings import embedder as module


@pytest.mark.parametrize("sdk_available", [False, True], ids=["no-sdk", "sdk"])
@pytest.mark.parametrize("credential", [None, "synthetic-f4-key"], ids=["no-key", "key"])
def test_openai_backend_is_rejected_at_construction(monkeypatch, sdk_available, credential):
    create = Mock(side_effect=AssertionError("Unexpected OpenAI SDK invocation"))
    fake_sdk = SimpleNamespace(Embedding=SimpleNamespace(create=create))
    monkeypatch.setitem(sys.modules, "openai", fake_sdk if sdk_available else None)
    monkeypatch.setattr(module.settings, "openai_api_key", credential)
    namespace = runpy.run_path(module.__file__)
    embedder = namespace["Embedder"]
    model = Mock(side_effect=AssertionError("Unexpected local model initialization"))
    shim = Mock(side_effect=AssertionError("Unexpected shim invocation"))
    monkeypatch.setitem(embedder.__init__.__globals__, "SentenceTransformer", model)
    monkeypatch.setattr(embedder, "_shim_embed", shim)

    config = namespace["EmbedderConfig"](backend="openai")
    with pytest.raises(ValueError, match="Unsupported embedding backend"):
        embedder(config)
    assert config.backend == "openai"
    create.assert_not_called()
    model.assert_not_called()
    shim.assert_not_called()
