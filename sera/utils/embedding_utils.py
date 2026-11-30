"""Synchronous compatibility helper for real SentenceTransformer embeddings."""

import logging
from typing import List, Sequence

from sera.embeddings.validation import EmbeddingError, validate_embeddings

logger = logging.getLogger(__name__)

_ST_IMPORT_ERROR = None
try:
    from sentence_transformers import SentenceTransformer

    _ST_AVAILABLE = True
except Exception as exc:
    SentenceTransformer = None
    _ST_AVAILABLE = False
    _ST_IMPORT_ERROR = exc


class EmbeddingClient:
    def __init__(self, model_name: str = "all-MiniLM-L6-v2"):
        self.model_name = model_name
        if not _ST_AVAILABLE or SentenceTransformer is None:
            raise EmbeddingError(
                "Sentence Transformers dependency is unavailable"
            ) from _ST_IMPORT_ERROR
        try:
            logger.info("Loading SentenceTransformer")
            self._model = SentenceTransformer(model_name)
        except Exception as exc:
            raise EmbeddingError("Failed to initialize SentenceTransformer") from exc

    def embed_text(self, text: str) -> List[float]:
        return self.embed_texts([text])[0]

    def embed_texts(self, texts: Sequence[str]) -> List[List[float]]:
        if not texts:
            return []
        try:
            embeddings = self._model.encode(list(texts), convert_to_numpy=False)
            if hasattr(embeddings, "tolist"):
                embeddings = embeddings.tolist()
            elif isinstance(embeddings, (list, tuple)):
                embeddings = [row.tolist() if hasattr(row, "tolist") else row for row in embeddings]
        except Exception as exc:
            raise EmbeddingError("SentenceTransformer embedding execution failed") from exc
        return validate_embeddings(embeddings, len(texts))
