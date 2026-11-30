"""Ordered, asynchronous embedding batches with explicit backend selection."""

from __future__ import annotations

import asyncio
import hashlib
import logging
import math
from dataclasses import dataclass
from numbers import Real
from pathlib import Path
from typing import Iterable

from sera.configs.config import settings
from sera.embeddings.manifest import EmbeddingManifest
from sera.embeddings.validation import EmbeddingError, validate_embeddings

logger = logging.getLogger(__name__)

_MINILM = "sentence-transformers/all-MiniLM-L6-v2"
_MINILM_REVISION = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
_SHIM = EmbeddingManifest("shim", "sera-sha256", "1", 384, "l2")

_ST_IMPORT_ERROR = None
try:
    from sentence_transformers import SentenceTransformer
    from sentence_transformers.models import Normalize, Pooling, Transformer

    _HAS_ST = True
except Exception as exc:
    SentenceTransformer = None
    _HAS_ST = False
    _ST_IMPORT_ERROR = exc

try:
    import torch

    _HAS_TORCH = True
except Exception:
    torch = None
    _HAS_TORCH = False


class UnsupportedEmbeddingBackend(ValueError):
    """The configured backend is unavailable by design."""


@dataclass
class EmbedderConfig:
    backend: str = settings.embed_backend
    model_name: str = getattr(settings, "embed_model_name", "all-MiniLM-L6-v2")
    batch_size: int = int(getattr(settings, "embed_batch_size", 64))
    device: str = getattr(settings, "embed_device", "auto")
    retry_attempts: int = int(getattr(settings, "embed_retry_attempts", 3))
    retry_backoff: float = 1.0


class Embedder:
    def __init__(self, cfg: EmbedderConfig | None = None):
        self.cfg = cfg or EmbedderConfig()
        self._backend = self.cfg.backend
        if self._backend not in ("sentence-transformers", "shim"):
            raise UnsupportedEmbeddingBackend(
                "Unsupported embedding backend. Use 'sentence-transformers' or 'shim' for tests."
            )
        self._batch_policy()
        self._model = None
        if self._backend == "sentence-transformers":
            if not _HAS_ST or SentenceTransformer is None:
                raise EmbeddingError(
                    "Sentence Transformers dependency is unavailable"
                ) from _ST_IMPORT_ERROR
            self._init_sentence_transformer()
        else:
            self._manifest = _SHIM

    @property
    def manifest(self) -> EmbeddingManifest:
        return self._manifest

    def _batch_policy(self) -> tuple[int, int, float]:
        batch_size, attempts, backoff = (
            self.cfg.batch_size,
            self.cfg.retry_attempts,
            self.cfg.retry_backoff,
        )
        if type(batch_size) is not int or batch_size <= 0:
            raise ValueError("batch_size must be a positive integer")
        if type(attempts) is not int or attempts <= 0:
            raise ValueError("retry_attempts must be a positive integer")
        if (
            isinstance(backoff, bool)
            or not isinstance(backoff, Real)
            or not math.isfinite(backoff)
            or backoff < 0
        ):
            raise ValueError("retry_backoff must be finite and nonnegative")
        return batch_size, attempts, min(float(backoff), 30.0)

    def _init_sentence_transformer(self) -> None:
        try:
            device = self._resolve_device(self.cfg.device)
            logger.info("Loading SentenceTransformer")
            if self.cfg.model_name not in ("all-MiniLM-L6-v2", _MINILM) or Path(_MINILM).exists():
                raise ValueError("Only the pinned MiniLM repository is supported")
            self._model = SentenceTransformer(_MINILM, revision=_MINILM_REVISION)
            self._manifest = self._identify_model()
            if _HAS_TORCH and device != "cpu":
                self._model.to(device)
        except Exception as exc:
            raise EmbeddingError("Failed to initialize SentenceTransformer") from exc

    def _identify_model(self) -> EmbeddingManifest:
        modules = list(self._model.children())
        if [type(module) for module in modules] != [Transformer, Pooling, Normalize]:
            raise ValueError("Unexpected MiniLM module layout")
        config = modules[0].auto_model.config
        if config._commit_hash != _MINILM_REVISION or config._name_or_path != _MINILM:
            raise ValueError("Loaded MiniLM artifact identity cannot be verified")
        return EmbeddingManifest(
            "sentence-transformers",
            _MINILM,
            _MINILM_REVISION,
            self._model.get_sentence_embedding_dimension(),
            "l2",
        )

    @staticmethod
    def _resolve_device(device_cfg: str) -> str:
        if device_cfg == "auto":
            if _HAS_TORCH and torch.cuda.is_available():
                return "cuda"
            if _HAS_TORCH and getattr(torch, "has_mps", False):
                if torch.backends.mps.is_available():
                    return "mps"
            return "cpu"
        return device_cfg

    async def embed_chunks(self, texts: Iterable[str]) -> list[list[float]]:
        """Return one vector per input in order, or raise for the whole request."""
        inputs = list(texts)
        if not inputs:
            return []
        if self._backend == "shim":
            return [self._shim_embed(text) for text in inputs]

        batch_size, attempts, initial_delay = self._batch_policy()
        results = []
        for offset in range(0, len(inputs), batch_size):
            batch = inputs[offset : offset + batch_size]
            delay = initial_delay
            for attempt in range(1, attempts + 1):
                try:
                    raw = await asyncio.to_thread(self._encode_sentence_transformers, batch)
                except MemoryError as exc:
                    raise EmbeddingError(f"{self._backend} embedding ran out of memory") from exc
                except Exception as exc:
                    if attempt == attempts:
                        raise EmbeddingError(
                            f"{self._backend} embedding batch failed after {attempts} attempt(s)"
                        ) from exc
                    logger.warning(
                        "%s embedding batch attempt %d failed; retrying", self._backend, attempt
                    )
                    await asyncio.sleep(delay)
                    delay = min(delay * 2, 30.0)
                else:
                    break

            vectors = validate_embeddings(raw, len(batch), self.manifest.dimension)
            results.extend(vectors)
        return results

    def _encode_sentence_transformers(self, texts: list[str]):
        embeddings = self._model.encode(
            texts,
            batch_size=len(texts),
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        return embeddings.tolist() if hasattr(embeddings, "tolist") else embeddings

    def _shim_embed(self, text: str) -> list[float]:
        """Produce a deterministic vector for the explicitly selected test backend."""
        dim = self.manifest.dimension
        digest = hashlib.sha256(text.encode("utf-8")).digest()
        vector = [float(digest[i % len(digest)]) / 255.0 for i in range(dim)]
        norm = math.sqrt(sum(x * x for x in vector))
        return [x / norm for x in vector] if norm > 0 else vector
