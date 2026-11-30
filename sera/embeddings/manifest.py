"""Immutable identity of a producer's embedding space."""

import json
from dataclasses import asdict, dataclass


class EmbeddingCompatibilityError(RuntimeError):
    """An embedding producer, collection or catalog binding is incompatible."""


@dataclass(frozen=True, slots=True)
class EmbeddingManifest:
    backend: str
    model: str
    revision: str
    dimension: int
    normalization: str

    def __post_init__(self) -> None:
        for value in (self.backend, self.model, self.revision):
            if type(value) is not str or not value or value != value.strip():
                raise ValueError("Embedding identity fields must be nonempty strings")
        if type(self.dimension) is not int or self.dimension <= 0:
            raise ValueError("Embedding dimension must be a positive integer")
        if type(self.normalization) is not str or self.normalization not in ("l2", "none"):
            raise ValueError("Unsupported embedding normalization convention")

    def to_json(self) -> str:
        return json.dumps(asdict(self), sort_keys=True, separators=(",", ":"))

    @classmethod
    def from_json(cls, value: object) -> "EmbeddingManifest":
        if type(value) is not str:
            raise EmbeddingCompatibilityError("Missing or malformed embedding manifest")
        try:
            manifest = cls(**json.loads(value))
            if manifest.to_json() != value:
                raise ValueError("Noncanonical embedding manifest")
        except (TypeError, ValueError) as exc:
            raise EmbeddingCompatibilityError("Malformed embedding manifest") from exc
        return manifest


def require_compatible(expected: EmbeddingManifest, incoming: EmbeddingManifest | None) -> None:
    if type(incoming) is not EmbeddingManifest or incoming != expected:
        raise EmbeddingCompatibilityError("Incompatible or missing embedding manifest")
