"""APEX-114: BM25 lexical + semantic hybrid search.

Two complementary rankings over the same document/chunk corpus,
fused into one score:

* **BM25** (OKAPI) - classic lexical relevance with term-frequency
  saturation and document-length normalization. Exact term matches
  with rare terms win.
* **Semantic** - cosine similarity over deterministic hashed
  embeddings built from word unigrams plus character 3/4/5-grams.
  Char n-grams give fuzzy matching (plurals, typos, morphological
  variants) that pure token equality misses, without any external
  model download.

Fusion normalizes BM25 by the query's maximum BM25 score and blends
``w_lex * bm25_norm + w_sem * cosine`` (weights configurable per
query, validated non-negative with positive sum). Documents can be
added directly or fed from `apex.memory.chunker` — chunk refs are
preserved as document ids so hits cite stable chunk references.
Ranking is deterministic: score-descending, doc-id tie-break.
"""
from __future__ import annotations

import hashlib
import math
import re
from dataclasses import dataclass

_TOKEN_RE = re.compile(r"[a-z0-9]+")
_STOPWORDS = frozenset({
    "a", "an", "the", "is", "are", "was", "were", "of", "to", "in", "on",
    "for", "and", "or", "with", "by", "at", "from", "that", "this", "it",
    "as", "be", "can", "how", "what", "when", "where", "which", "who",
})


def tokenize(text: str, *, stopwords: bool = True) -> list[str]:
    tokens = _TOKEN_RE.findall(text.lower())
    if stopwords:
        tokens = [t for t in tokens if t not in _STOPWORDS]
    return tokens


def _hash_index(item: str, dim: int) -> int:
    digest = hashlib.md5(item.encode("utf-8")).digest()
    return int.from_bytes(digest[:4], "little") % dim


@dataclass
class HybridHit:
    doc_id: str
    text: str
    score: float
    bm25_score: float
    semantic_score: float
    rank: int

    def to_dict(self) -> dict:
        return {"doc_id": self.doc_id, "text": self.text, "score": self.score,
                "bm25_score": self.bm25_score, "semantic_score": self.semantic_score,
                "rank": self.rank}


class HybridSearcher:
    """BM25 + hashed-semantic hybrid search over a small corpus."""

    def __init__(self, *, embedding_dim: int = 512, k1: float = 1.5, b: float = 0.75):
        if embedding_dim < 16:
            raise ValueError(f"embedding_dim must be >= 16, got {embedding_dim}")
        if k1 < 0:
            raise ValueError(f"k1 must be >= 0, got {k1}")
        if not 0.0 <= b <= 1.0:
            raise ValueError(f"b must be in [0, 1], got {b}")
        self.embedding_dim = embedding_dim
        self.k1 = k1
        self.b = b
        self._docs: dict[str, str] = {}
        self._tokens: dict[str, list[str]] = {}
        self._vectors: dict[str, list[float]] = {}
        self._dirty = True
        self._df: dict[str, int] = {}
        self._avgdl = 0.0

    # -- indexing ---------------------------------------------------------------
    def add_document(self, doc_id: str, text: str) -> None:
        """Add (or replace) a document and index it."""
        if not doc_id:
            raise ValueError("doc_id must be non-empty")
        self._docs[doc_id] = text
        self._tokens[doc_id] = tokenize(text)
        self._vectors[doc_id] = self._embed(text)
        self._dirty = True

    def add_chunks(self, chunks) -> int:
        """Index chunker chunks (objects with .ref/.text); returns count added."""
        count = 0
        for chunk in chunks:
            self.add_document(chunk.ref, chunk.text)
            count += 1
        return count

    def remove_document(self, doc_id: str) -> bool:
        if doc_id not in self._docs:
            return False
        del self._docs[doc_id], self._tokens[doc_id], self._vectors[doc_id]
        self._dirty = True
        return True

    def __len__(self) -> int:
        return len(self._docs)

    def _rebuild_stats(self) -> None:
        if not self._dirty:
            return
        df: dict[str, int] = {}
        total_len = 0
        for toks in self._tokens.values():
            total_len += len(toks)
            for term in set(toks):
                df[term] = df.get(term, 0) + 1
        self._df = df
        self._avgdl = (total_len / len(self._tokens)) if self._tokens else 0.0
        self._dirty = False

    # -- embeddings ---------------------------------------------------------------
    def _embed(self, text: str) -> list[float]:
        vec = [0.0] * self.embedding_dim
        for tok in tokenize(text, stopwords=False):
            vec[_hash_index(f"w:{tok}", self.embedding_dim)] += 1.0
            padded = f"#{tok}#"
            for n in (3, 4, 5):
                for i in range(len(padded) - n + 1):
                    vec[_hash_index(f"g{n}:{padded[i:i + n]}", self.embedding_dim)] += 0.5
        norm = math.sqrt(sum(v * v for v in vec))
        if norm > 0:
            vec = [v / norm for v in vec]
        return vec

    @staticmethod
    def _cosine(a: list[float], b: list[float]) -> float:
        return sum(x * y for x, y in zip(a, b))

    # -- scoring --------------------------------------------------------------------
    def bm25_scores(self, query: str) -> dict[str, float]:
        """Raw BM25 score per document for `query`."""
        self._rebuild_stats()
        qterms = tokenize(query)
        n_docs = len(self._tokens)
        scores: dict[str, float] = {}
        if n_docs == 0 or not qterms:
            return scores
        for doc_id, toks in self._tokens.items():
            if not toks:
                scores[doc_id] = 0.0
                continue
            tf: dict[str, int] = {}
            for t in toks:
                tf[t] = tf.get(t, 0) + 1
            dl = len(toks)
            score = 0.0
            for term in qterms:
                f = tf.get(term, 0)
                if not f:
                    continue
                df = self._df.get(term, 0)
                idf = math.log(1.0 + (n_docs - df + 0.5) / (df + 0.5))
                denom = f + self.k1 * (1.0 - self.b + self.b * dl / self._avgdl) if self._avgdl else f
                score += idf * (f * (self.k1 + 1.0) / denom)
            scores[doc_id] = score
        return scores

    def semantic_scores(self, query: str) -> dict[str, float]:
        qvec = self._embed(query)
        return {doc_id: self._cosine(qvec, vec) for doc_id, vec in self._vectors.items()}

    def search(self, query: str, *, top_k: int = 10,
               bm25_weight: float = 0.5, semantic_weight: float = 0.5) -> list[HybridHit]:
        """Hybrid ranking: weight-blended normalized BM25 + cosine."""
        if top_k < 1:
            raise ValueError(f"top_k must be >= 1, got {top_k}")
        if bm25_weight < 0 or semantic_weight < 0 or (bm25_weight + semantic_weight) == 0:
            raise ValueError("weights must be non-negative with positive sum")
        total_w = bm25_weight + semantic_weight
        wb, ws = bm25_weight / total_w, semantic_weight / total_w

        bm25 = self.bm25_scores(query)
        sem = self.semantic_scores(query)
        max_bm25 = max(bm25.values(), default=0.0)
        hits: list[HybridHit] = []
        for doc_id in self._docs:
            b = bm25.get(doc_id, 0.0)
            s = sem.get(doc_id, 0.0)
            fused = wb * (b / max_bm25 if max_bm25 > 0 else 0.0) + ws * s
            hits.append(HybridHit(doc_id=doc_id, text=self._docs[doc_id],
                                  score=fused, bm25_score=b, semantic_score=s, rank=0))
        hits.sort(key=lambda h: (-h.score, h.doc_id))
        hits = hits[:top_k]
        for i, hit in enumerate(hits, start=1):
            hit.rank = i
        return hits


__all__ = [
    "HybridHit",
    "HybridSearcher",
    "tokenize",
]
