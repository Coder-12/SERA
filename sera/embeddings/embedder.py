"""Ordered, asynchronous embedding batches with explicit backend selection."""

from __future__ import annotations

import asyncio
import hashlib
import logging
import math
from dataclasses import dataclass
from numbers import Real
from typing import Iterable

from sera.configs.config import settings
from sera.embeddings.validation import EmbeddingError, validate_embeddings

logger = logging.getLogger(__name__)

_ST_IMPORT_ERROR = None
try:
    from sentence_transformers import SentenceTransformer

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

_OPENAI_IMPORT_ERROR = None
try:
    import openai

    _HAS_OPENAI = True
except Exception as exc:
    openai = None
    _HAS_OPENAI = False
    _OPENAI_IMPORT_ERROR = exc


@dataclass
class EmbedderConfig:
    backend: str = getattr(settings, "embed_backend", "sentence-transformers")
    model_name: str = getattr(settings, "embed_model_name", "all-MiniLM-L6-v2")
    batch_size: int = int(getattr(settings, "embed_batch_size", 64))
    device: str = getattr(settings, "embed_device", "auto")
    retry_attempts: int = int(getattr(settings, "embed_retry_attempts", 3))
    retry_backoff: float = 1.0
    openai_model: str = getattr(settings, "openai_embed_model", "text-embedding-3-small")


class Embedder:
    def __init__(self, cfg: EmbedderConfig | None = None):
        self.cfg = cfg or EmbedderConfig()
        self._backend = self.cfg.backend
        self._batch_policy()
        self._model = None
        if self._backend == "sentence-transformers":
            if not _HAS_ST or SentenceTransformer is None:
                raise EmbeddingError(
                    "Sentence Transformers dependency is unavailable"
                ) from _ST_IMPORT_ERROR
            self._init_sentence_transformer()
        elif self._backend == "openai":
            self._require_openai_client()
            if not getattr(settings, "openai_api_key", None):
                raise EmbeddingError("OpenAI credentials are required")
        elif self._backend != "shim":
            raise ValueError("Unsupported embedding backend")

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
            self._model = SentenceTransformer(self.cfg.model_name)
            if _HAS_TORCH and device != "cpu":
                self._model.to(device)
        except Exception as exc:
            raise EmbeddingError("Failed to initialize SentenceTransformer") from exc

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

    @staticmethod
    def _require_openai_client() -> None:
        if not _HAS_OPENAI or openai is None:
            raise EmbeddingError(
                "OpenAI client dependency is unavailable"
            ) from _OPENAI_IMPORT_ERROR

    async def embed_chunks(self, texts: Iterable[str]) -> list[list[float]]:
        """Return one vector per input in order, or raise for the whole request."""
        inputs = list(texts)
        if not inputs:
            return []
        if self._backend == "shim":
            return [self._shim_embed(text) for text in inputs]
        if self._backend == "openai":
            self._require_openai_client()
            encode = self._encode_openai
        else:
            encode = self._encode_sentence_transformers

        batch_size, attempts, initial_delay = self._batch_policy()
        results = []
        dimension = None
        for offset in range(0, len(inputs), batch_size):
            batch = inputs[offset : offset + batch_size]
            delay = initial_delay
            for attempt in range(1, attempts + 1):
                try:
                    raw = await asyncio.to_thread(encode, batch)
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

            vectors = validate_embeddings(raw, len(batch), dimension)
            dimension = len(vectors[0])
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

    def _encode_openai(self, texts: list[str]):
        # The legacy SDK call is retained for the separately scoped F4 decision.
        vectors = []
        for text in texts:
            response = openai.Embedding.create(input=text, model=self.cfg.openai_model)
            vectors.append(response["data"][0]["embedding"])
        return vectors

    def _shim_embed(self, text: str, dim: int = 384) -> list[float]:
        """Produce a deterministic vector for the explicitly selected test backend."""
        digest = hashlib.sha256(text.encode("utf-8")).digest()
        vector = [float(digest[i % len(digest)]) / 255.0 for i in range(dim)]
        norm = math.sqrt(sum(x * x for x in vector))
        return [x / norm for x in vector] if norm > 0 else vector
