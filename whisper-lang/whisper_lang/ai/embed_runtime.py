"""WHISP-345: First-class `embed(text)` local/API embedding vector primitive."""

from __future__ import annotations

import hashlib
import math
from typing import List


def cosine_similarity(a: List[float], b: List[float]) -> float:
    if len(a) != len(b) or not a:
        raise ValueError("Vectors must be non-empty and of equal dimension")
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    if na == 0.0 or nb == 0.0:
        return 0.0
    return dot / (na * nb)


class EmbedRuntime:
    """Computes normalized deterministic local embeddings (or delegates to a custom encoder)."""

    def __init__(self, dims: int = 64) -> None:
        if dims < 1:
            raise ValueError("dims must be >= 1")
        self.dims = dims

    def embed(self, text: str) -> List[float]:
        vec = [0.0] * self.dims
        tokens = [t.strip(".,!?;:\"'()[]{}").lower() for t in text.split() if t.strip()]
        if not tokens:
            return vec
        for tok in tokens:
            digest = hashlib.sha256(tok.encode("utf-8")).digest()
            idx = int.from_bytes(digest[:4], "little") % self.dims
            sign = 1.0 if (digest[4] & 1) == 0 else -1.0
            vec[idx] += sign
        norm = math.sqrt(sum(v * v for v in vec))
        if norm > 0.0:
            vec = [v / norm for v in vec]
        return vec
