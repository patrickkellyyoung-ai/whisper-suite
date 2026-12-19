"""WHISP-429: std.vec hybrid search - BM25 lexical + cosine semantic fusion.

Composes the WHISP-427 :class:`~whisper_lang.stdlib.vec_lib.VectorIndex`
with a classic Okapi BM25 lexical ranker over the same documents:

>>> idx = HybridIndex(dim=64)
... idx.add("cats", "cats and kittens are small animals")
... idx.add("bonds", "bond yields rose in the market today")
... [h.id for h in idx.search("kittens animals", k=1)]
['cats']

Fusion modes:
* ``"weighted"`` (default): min-max normalize cosine and BM25 scores
  over the candidate set, then ``alpha * cosine + (1-alpha) * bm25``.
  ``alpha=1`` is pure semantic, ``alpha=0`` is pure lexical.
* ``"rrf"``: reciprocal-rank fusion (``1 / (60 + rank)`` per ranking).

Documents carry text (for BM25) plus a vector (explicit, or a
deterministic :func:`hash_embed` of the text when none is given), and
optional metadata filtered exactly like ``std.vec``.
:func:`HybridIndex.explain` breaks a BM25 score into per-term
contributions so rankings are auditable.
"""
from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass, field
from typing import Optional

from whisper_lang.stdlib.vec_lib import VectorIndex, cosine_similarity, hash_embed, tokenize

__all__ = ["HybridIndex", "HybridHit", "bm25_scores_for"]

_RRF_K = 60


@dataclass(frozen=True)
class HybridHit:
    id: str
    score: float          # fused score (higher is better)
    cosine: float         # raw cosine similarity in [-1, 1]
    bm25: float           # raw BM25 score (>= 0)
    text: str = ""
    metadata: dict = field(default_factory=dict)


def bm25_scores_for(query_tokens, doc_tokens_list, idf, avgdl, k1=1.5, b=0.75):
    """BM25 of one query against many docs. Returns one score per doc."""
    scores = []
    for toks in doc_tokens_list:
        tf = Counter(toks)
        dl = len(toks)
        denom_norm = 1.0 - b + (b * dl / avgdl if avgdl else 0.0)
        s = 0.0
        for term in query_tokens:
            f = tf.get(term, 0)
            if f:
                s += idf.get(term, 0.0) * (f * (k1 + 1.0)) / (f + k1 * denom_norm)
        scores.append(s)
    return scores


class HybridIndex:
    """Text + vector store with fused BM25/cosine ranking."""

    def __init__(self, dim: int = 64):
        self._dim = dim
        self._vectors = VectorIndex(dim=dim)
        self._texts: dict = {}
        self._tokens: dict = {}

    def __len__(self) -> int:
        return len(self._texts)

    def __contains__(self, item_id: str) -> bool:
        return item_id in self._texts

    def add(self, item_id: str, text: str, vector=None, metadata=None) -> None:
        if vector is None:
            vector = hash_embed(text, dim=self._dim)
        self._vectors.add(item_id, vector, metadata)
        self._texts[item_id] = text
        self._tokens[item_id] = tokenize(text)

    def remove(self, item_id: str) -> bool:
        existed = self._vectors.remove(item_id)
        self._texts.pop(item_id, None)
        self._tokens.pop(item_id, None)
        return existed

    def ids(self) -> list:
        return sorted(self._texts)

    # -- scoring internals --
    def _idf(self) -> tuple:
        n = len(self._tokens)
        df: Counter = Counter()
        total_len = 0
        for toks in self._tokens.values():
            total_len += len(toks)
            for term in set(toks):
                df[term] += 1
        idf = {t: math.log(1.0 + (n - c + 0.5) / (c + 0.5)) for t, c in df.items()}
        avgdl = total_len / n if n else 0.0
        return idf, avgdl

    def _raw_scores(self, query_text: str, query_vector) -> list:
        """[(id, cosine, bm25)] for every stored doc, corpus order = sorted ids."""
        if query_vector is None:
            query_vector = hash_embed(query_text, dim=self._dim)
        qtokens = tokenize(query_text)
        ids = self.ids()
        idf, avgdl = self._idf()
        bm25s = bm25_scores_for(qtokens, [self._tokens[i] for i in ids], idf, avgdl)
        rows = []
        for item_id, bm in zip(ids, bm25s):
            vec, meta = self._vectors.get(item_id)
            rows.append((item_id, cosine_similarity(query_vector, vec), bm, meta))
        return rows

    # -- public search --
    def search(self, query_text: str, query_vector=None, k: int = 10,
               alpha: float = 0.5, mode: str = "weighted", filter=None) -> list:
        """Fused ranking. ``alpha`` is the semantic (cosine) weight."""
        if mode not in ("weighted", "rrf"):
            raise ValueError(f"mode must be 'weighted' or 'rrf', got {mode!r}")
        if not 0.0 <= alpha <= 1.0:
            raise ValueError(f"alpha must be in [0, 1], got {alpha}")
        if k < 0:
            raise ValueError(f"k must be >= 0, got {k}")
        rows = self._raw_scores(query_text, query_vector)
        if filter is not None:
            rows = [r for r in rows if VectorIndex._passes(r[3], filter)]
        if not rows:
            return []

        def norm(values):
            lo, hi = min(values), max(values)
            if hi == lo:
                return [0.0] * len(values)
            return [(v - lo) / (hi - lo) for v in values]

        cos_n = norm([r[1] for r in rows])
        bm_n = norm([r[2] for r in rows])
        if mode == "weighted":
            fused = [alpha * c + (1.0 - alpha) * b for c, b in zip(cos_n, bm_n)]
            order = sorted(range(len(rows)), key=lambda i: (-fused[i], rows[i][0]))
            scores = fused
        else:  # reciprocal-rank fusion over the two rankings
            def ranks(values):
                order_idx = sorted(range(len(values)), key=lambda i: (-values[i], rows[i][0]))
                r = [0] * len(values)
                for rank, i in enumerate(order_idx):
                    r[i] = rank
                return r

            cr, br = ranks([r[1] for r in rows]), ranks([r[2] for r in rows])
            scores = [alpha / (_RRF_K + cr[i]) + (1.0 - alpha) / (_RRF_K + br[i])
                      for i in range(len(rows))]
            order = sorted(range(len(rows)), key=lambda i: (-scores[i], rows[i][0]))

        hits = []
        for i in order[:k]:
            item_id, cos, bm, meta = rows[i]
            hits.append(HybridHit(item_id, scores[i], cos, bm,
                                  self._texts.get(item_id, ""), dict(meta)))
        return hits

    def explain(self, item_id: str, query_text: str) -> dict:
        """Per-term BM25 breakdown for one doc: ``{term: contribution}``
        plus ``total``. Contributions sum exactly to the BM25 score."""
        if item_id not in self._tokens:
            raise KeyError(f"unknown id {item_id!r}")
        toks = self._tokens[item_id]
        idf, avgdl = self._idf()
        k1, b = 1.5, 0.75
        tf = Counter(toks)
        denom_norm = 1.0 - b + (b * len(toks) / avgdl if avgdl else 0.0)
        parts: dict = {}
        total = 0.0
        for term in dict.fromkeys(tokenize(query_text)):
            f = tf.get(term, 0)
            contrib = (idf.get(term, 0.0) * (f * (k1 + 1.0)) / (f + k1 * denom_norm)
                       if f else 0.0)
            parts[term] = contrib
            total += contrib
        parts["total"] = total
        return parts
