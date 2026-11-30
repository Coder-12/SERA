from sera.embeddings.manifest import EmbeddingManifest


def synthetic_manifest(dimension):
    return EmbeddingManifest("test", "deterministic-fixture", "1", dimension, "none")
