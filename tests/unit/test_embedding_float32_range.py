import math

import numpy as np
import pytest

from sera.embeddings.validation import EmbeddingError, validate_embeddings

FLOAT32_MAX = float(np.finfo(np.float32).max)


@pytest.mark.parametrize("sign", [1, -1], ids=["positive", "negative"])
@pytest.mark.parametrize(
    "magnitude",
    [1e100, math.nextafter(FLOAT32_MAX, math.inf), int(FLOAT32_MAX) + 1],
    ids=["chroma-overflow", "adjacent-float", "adjacent-integer"],
)
def test_rejects_values_outside_float32_finite_range(sign, magnitude):
    with pytest.raises(EmbeddingError, match="float32 finite range"):
        validate_embeddings([[sign * magnitude, 0.25]], 1)


def test_accepts_both_exact_float32_endpoints():
    vector = [FLOAT32_MAX, -FLOAT32_MAX]
    assert validate_embeddings([vector], 1) == [vector]


def test_preserves_ordinary_values_without_float32_quantization():
    vector = [0.1, -0.123456789012345, 1.0 + 2**-40, 1e-60]
    assert validate_embeddings([vector], 1) == [vector]
