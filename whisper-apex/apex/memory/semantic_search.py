"""Embedding-backed semantic retrieval for Whisper APEX."""

from __future__ import annotations

import hashlib
import math
import re
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence


@dataclass(frozen=True)
class SemanticDocument:
    id: str
    text: str
    embedding: List[float]
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class SearchResult:
    id: str
    text: str
    score: float
    metadata: Dict[str, Any] = field(default_factory=dict)


def default_embed(text: str, dim: int = 128) -> List[float]:
    """Deterministic L2-normalized hashed token+trigram embedding."""
    vec = [0.0] * dim
    tokens = re.findall(r"[a-z0-9_]+", text.lower())
    for tok in tokens:
        h = int.from_bytes(hashlib.blake2b(tok.encode("utf-8"), digest_size=4).digest(), "little")
        vec[h % dim] += 1.0
        for i in range(max(0, len(tok) - 2)):
            tri = tok[i : i + 3]
            ht = int.from_bytes(hashlib.blake2b(tri.encode("utf-8"), digest_size=4).digest(), "little")
            vec[ht % dim] += 0.5
    norm = math.sqrt(sum(v * v for v in vec))
    if norm > 0.0:
        vec = [v / norm for v in vec]
    return vec


def cosine_similarity(a: Sequence[float], b: Sequence[float]) -> float:
    """Compute cosine similarity between two equal-length vectors."""
    if len(a) != len(b):
        raise ValueError(f"Vector length mismatch: {len(a)} vs {len(b)}")
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    if na == 0.0 or nb == 0.0:
        return 0.0
    return dot / (na * nb)


class SemanticIndex:
    """In-memory embedding-backed semantic retrieval index."""

    def __init__(self, embed_fn: Optional[Callable[[str], List[float]]] = None) -> None:
        self._embed = embed_fn or default_embed
        self._docs: Dict[str, SemanticDocument] = {}

    def add(
        self,
        doc_id: str,
        text: str,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> SemanticDocument:
        emb = self._embed(text)
        doc = SemanticDocument(id=doc_id, text=text, embedding=emb, metadata=dict(metadata or {}))
        self._docs[doc_id] = doc
        return doc

    def search(self, query: str, top_k: int = 5) -> List[SearchResult]:
        if not self._docs:
            return []
        q_emb = self._embed(query)
        scored = [
            SearchResult(
                id=doc.id,
                text=doc.text,
                score=cosine_similarity(q_emb, doc.embedding),
                metadata=doc.metadata,
            )
            for doc in self._docs.values()
        ]
        scored.sort(key=lambda r: r.score, reverse=True)
        return scored[:top_k]
