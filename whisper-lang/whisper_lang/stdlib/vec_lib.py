"""WHISP-427: std.vec - built-in local semantic vector index.

A dependency-free, in-process vector index over plain Python floats:

>>> idx = VectorIndex()
... idx.add("doc1", [1.0, 0.0], {"kind": "note"})
... idx.add("doc2", [0.0, 1.0], {"kind": "code"})
... [h.id for h in idx.search([1.0, 0.1], k=2, filter={"kind": "note"})]
['doc1']

Features: cosine / L2 / dot-product search, metadata filtering (equality
dict or predicate callable), radius search, upsert/remove, JSON
persistence (``save``/``load`` returning the shared stdlib ``Result``),
and a deterministic hashing text embedder (:func:`hash_embed`) so text
can be indexed/searched locally without any embedding model.
"""
from __future__ import annotations

import hashlib
import json
import math
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Optional, Union

from whisper_lang.stdlib.fs import Err, FsError, Ok

__all__ = [
    "VectorIndex", "SearchHit", "hash_embed", "tokenize", "cosine_similarity",
]

Metrics = ("cosine", "l2", "dot")


def tokenize(text: str) -> list:
    return re.findall(r"[a-z0-9]+", text.lower())


def hash_embed(text: str, dim: int = 64) -> list:
    """Deterministic bag-of-words hashing embedding (signed, L2-normalized).

    Same text -> same vector on every run/machine (SHA-256 based, no
    RNG state). Semantically: texts sharing vocabulary land close.
    """
    if dim <= 0:
        raise ValueError(f"dim must be positive, got {dim}")
    vec = [0.0] * dim
    for tok in tokenize(text):
        digest = hashlib.sha256(tok.encode("utf-8")).digest()
        bucket = int.from_bytes(digest[:4], "little") % dim
        sign = 1.0 if digest[4] % 2 == 0 else -1.0
        vec[bucket] += sign
    norm = math.sqrt(sum(v * v for v in vec))
    if norm:
        vec = [v / norm for v in vec]
    return vec


def cosine_similarity(a, b) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(x * x for x in b))
    if na == 0.0 or nb == 0.0:
        return 0.0
    return dot / (na * nb)


@dataclass(frozen=True)
class SearchHit:
    id: str
    score: float        # ordering key: higher is always better
    distance: float     # raw metric value (1-cosine, L2 distance, or -dot)
    metadata: dict = field(default_factory=dict)


@dataclass
class _Entry:
    vector: tuple
    metadata: dict
    norm: float


class VectorIndex:
    """Fixed-dimension vector store with metadata-filtered search."""

    def __init__(self, dim: Optional[int] = None):
        if dim is not None and dim <= 0:
            raise ValueError(f"dim must be positive, got {dim}")
        self._dim = dim
        self._items: dict = {}

    # -- basic stores --
    @property
    def dim(self) -> Optional[int]:
        return self._dim

    def __len__(self) -> int:
        return len(self._items)

    def __contains__(self, item_id: str) -> bool:
        return item_id in self._items

    def ids(self) -> list:
        return sorted(self._items)

    def _check_vector(self, vector, what="vector") -> tuple:
        try:
            vec = tuple(float(x) for x in vector)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{what} must be a sequence of numbers: {exc}") from exc
        if not vec:
            raise ValueError(f"{what} must not be empty")
        if not all(math.isfinite(x) for x in vec):
            raise ValueError(f"{what} must contain only finite numbers")
        if self._dim is None:
            self._dim = len(vec)
        elif len(vec) != self._dim:
            raise ValueError(
                f"{what} dim {len(vec)} != index dim {self._dim}")
        return vec

    def add(self, item_id: str, vector, metadata: Optional[dict] = None) -> None:
        """Insert or replace (upsert) one vector."""
        if not isinstance(item_id, str) or not item_id:
            raise ValueError("item_id must be a non-empty string")
        vec = self._check_vector(vector)
        norm = math.sqrt(sum(x * x for x in vec))
        self._items[item_id] = _Entry(vec, dict(metadata or {}), norm)

    def add_many(self, items) -> int:
        """Insert (id, vector[, metadata]) triples. Returns count added."""
        n = 0
        for item in items:
            if len(item) == 2:
                self.add(item[0], item[1])
            elif len(item) == 3:
                self.add(item[0], item[1], item[2])
            else:
                raise ValueError(f"item must be (id, vector[, metadata]), got {item!r}")
            n += 1
        return n

    def get(self, item_id: str):
        """``(vector_tuple, metadata_copy)`` or ``None`` when absent."""
        entry = self._items.get(item_id)
        if entry is None:
            return None
        return entry.vector, dict(entry.metadata)

    def remove(self, item_id: str) -> bool:
        return self._items.pop(item_id, None) is not None

    def clear(self) -> None:
        self._items.clear()

    def stats(self) -> dict:
        return {"count": len(self._items), "dim": self._dim}

    # -- search --
    @staticmethod
    def _passes(metadata: dict, flt) -> bool:
        if flt is None:
            return True
        if callable(flt):
            return bool(flt(dict(metadata)))
        if isinstance(flt, dict):
            return all(metadata.get(k) == v for k, v in flt.items())
        raise ValueError(f"filter must be a dict, callable, or None, got {type(flt).__name__}")

    def _score(self, query, entry: _Entry, metric: str, qnorm: float):
        if metric == "cosine":
            if qnorm == 0.0 or entry.norm == 0.0:
                sim = 0.0
            else:
                sim = sum(a * b for a, b in zip(query, entry.vector)) / (qnorm * entry.norm)
            return sim, 1.0 - sim
        if metric == "dot":
            dot = sum(a * b for a, b in zip(query, entry.vector))
            return dot, -dot
        # l2
        dist = math.sqrt(sum((a - b) ** 2 for a, b in zip(query, entry.vector)))
        return -dist, dist

    def search(self, query, k: int = 10, metric: str = "cosine",
               filter=None) -> list:
        """Top-k hits, best first. ``score`` is higher-is-better for every metric."""
        if metric not in Metrics:
            raise ValueError(f"metric must be one of {Metrics}, got {metric!r}")
        if k < 0:
            raise ValueError(f"k must be >= 0, got {k}")
        q = self._check_vector(query, "query") if self._dim is not None else tuple(
            float(x) for x in query)
        if not q:
            raise ValueError("query must not be empty")
        if self._dim is not None and len(q) != self._dim:
            raise ValueError(f"query dim {len(q)} != index dim {self._dim}")
        qnorm = math.sqrt(sum(x * x for x in q))
        hits = []
        for item_id, entry in self._items.items():
            if not self._passes(entry.metadata, filter):
                continue
            score, distance = self._score(q, entry, metric, qnorm)
            hits.append(SearchHit(item_id, score, distance, dict(entry.metadata)))
        hits.sort(key=lambda h: (-h.score, h.id))
        return hits[:k]

    def range_search(self, query, threshold: float, metric: str = "cosine",
                     filter=None) -> list:
        """All hits within ``threshold`` (similarity >= t for cosine/dot,
        distance <= t for l2), best first."""
        hits = self.search(query, k=len(self._items), metric=metric, filter=filter)
        if metric == "l2":
            return [h for h in hits if h.distance <= threshold]
        return [h for h in hits if h.score >= threshold]

    # -- persistence (stdlib Result) --
    def save(self, path: Union[str, Path]):
        """Write the index as JSON. ``Ok(path)`` or ``Err(FsError)``."""
        payload = {
            "format": "whisp-vec-v1",
            "dim": self._dim,
            "items": {i: {"vector": list(e.vector), "metadata": e.metadata}
                      for i, e in sorted(self._items.items())},
        }
        try:
            p = Path(path)
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        except OSError as exc:
            return Err(FsError("EIO", f"cannot save vector index: {exc}"))
        return Ok(str(path))

    @classmethod
    def load(cls, path: Union[str, Path]):
        """Load a saved index. ``Ok(VectorIndex)`` or ``Err(FsError)``."""
        p = Path(path)
        try:
            payload = json.loads(p.read_text(encoding="utf-8"))
        except FileNotFoundError:
            return Err(FsError("ENOENT", f"vector index not found: {p}"))
        except (OSError, json.JSONDecodeError) as exc:
            return Err(FsError("EIO", f"cannot read vector index: {exc}"))
        if not isinstance(payload, dict) or payload.get("format") != "whisp-vec-v1":
            return Err(FsError("EFORMAT", "not a whisp-vec-v1 index file"))
        index = cls(payload.get("dim"))
        try:
            for item_id, rec in payload.get("items", {}).items():
                index.add(item_id, rec["vector"], rec.get("metadata") or {})
        except (KeyError, TypeError, ValueError) as exc:
            return Err(FsError("EFORMAT", f"corrupt vector index entry {item_id!r}: {exc}"))
        return Ok(index)
