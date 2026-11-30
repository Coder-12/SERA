from unittest.mock import Mock

import pytest

from sera.cli import ingest_paper, ingest_query
from sera.configs.config import Settings
from sera.embeddings import embedder


@pytest.mark.parametrize(
    ("cli", "args"),
    [(ingest_paper, ["--id", "1234.5678"]), (ingest_query, ["--query", "offline"])],
    ids=["paper", "query"],
)
def test_removed_backend_config_exits_before_opening_storage(
    tmp_path, monkeypatch, caplog, cli, args
):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("EMBED_BACKEND", "openai")
    monkeypatch.setenv("OPENAI_API_KEY", "synthetic-f4-key")
    monkeypatch.setattr(cli, "settings", Settings(_env_file=None))
    monkeypatch.setattr("sys.argv", ["sera", *args])
    storage = Mock(side_effect=AssertionError("Unexpected ingestion storage initialization"))
    model = Mock(side_effect=AssertionError("Unexpected local model initialization"))
    shim = Mock(side_effect=AssertionError("Unexpected shim invocation"))
    monkeypatch.setattr(cli, "open_ingestion_storage", storage)
    monkeypatch.setattr(embedder, "SentenceTransformer", model)
    monkeypatch.setattr(embedder.Embedder, "_shim_embed", shim)

    with pytest.raises(SystemExit) as error:
        cli.run()

    assert error.value.code != 0
    assert "Unsupported embedding backend" in caplog.text
    assert "synthetic-f4-key" not in caplog.text
    storage.assert_not_called()
    model.assert_not_called()
    shim.assert_not_called()
    assert list(tmp_path.iterdir()) == []
