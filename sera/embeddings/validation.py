"""Structural and finite-range contract for ordered embedding batches."""

import math
from numbers import Real

# Largest finite IEEE 754 binary32 value: (2 - 2**-23) * 2**127.
_FLOAT32_MAX = float.fromhex("0x1.fffffep+127")


class EmbeddingError(RuntimeError):
    """A configured backend could not produce valid embeddings."""


def validate_embeddings(
    embeddings: object, count: int, dimension: int | None = None
) -> list[list[float]]:
    if not isinstance(embeddings, (list, tuple)) or len(embeddings) != count:
        raise EmbeddingError("Embedding count does not match input count")

    vectors = []
    for vector in embeddings:
        if not isinstance(vector, (list, tuple)) or not vector:
            raise EmbeddingError("Embedding vectors must be nonempty numeric sequences")
        if dimension is None:
            dimension = len(vector)
        if len(vector) != dimension:
            raise EmbeddingError("Embedding vector dimensions are inconsistent")
        if any(isinstance(value, bool) or not isinstance(value, Real) for value in vector):
            raise EmbeddingError("Embedding vector values must be real numbers")
        try:
            converted = [float(value) for value in vector]
        except OverflowError:
            raise EmbeddingError("Embedding vector values must be finite") from None
        if not all(math.isfinite(value) for value in converted):
            raise EmbeddingError("Embedding vector values must be finite")
        # Chroma casts to float32. Compare the source values so a just-outside
        # integer cannot round to the endpoint during Python float conversion.
        if any(not -_FLOAT32_MAX <= value <= _FLOAT32_MAX for value in vector):
            raise EmbeddingError("Embedding vector values must be within the float32 finite range")
        vectors.append(converted)

    return vectors
