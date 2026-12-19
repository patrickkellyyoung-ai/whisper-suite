"""WHISP-356: AI semantic equality & ranking (`ai.rank(query, items)`)."""

from __future__ import annotations

from typing import List, Sequence, Tuple

from whisper_lang.ai.embed_runtime import EmbedRuntime, cosine_similarity


def semantic_similarity(a: str, b: str, dims: int = 64) -> float:
    rt = EmbedRuntime(dims=dims)
    return cosine_similarity(rt.embed(a), rt.embed(b))


def rank(query: str, items: Sequence[str], dims: int = 64) -> List[Tuple[str, float]]:
    rt = EmbedRuntime(dims=dims)
    q_vec = rt.embed(query)
    scored = [(item, cosine_similarity(q_vec, rt.embed(item))) for item in items]
    scored.sort(key=lambda pair: pair[1], reverse=True)
    return scored
