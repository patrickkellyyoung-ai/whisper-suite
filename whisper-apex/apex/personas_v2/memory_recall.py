"""Persona memory search & semantic recall helper for Whisper APEX v2.0 Studio.

Provides lightweight, dependency-free semantic retrieval over the isolated
per-persona SQLite memories stored by ``PersonaMemoryStore``. Uses token
normalisation (simple stemming), IDF weighting, cosine similarity, plus
importance and recency boosts so the most relevant memories surface first.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import re
import time
from typing import Any, Dict, Iterable, List, Optional, Sequence

try:
    from .memory_store import PersonaMemoryStore
except ImportError:  # direct script execution
    from memory_store import PersonaMemoryStore

TOKEN = "APEX2-010_OK"

STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "but", "by", "for", "from",
    "had", "has", "have", "he", "her", "his", "i", "if", "in", "into", "is",
    "it", "its", "me", "my", "no", "not", "of", "on", "or", "our", "she",
    "so", "that", "the", "their", "them", "then", "there", "these", "they",
    "this", "to", "was", "we", "were", "will", "with", "you", "your", "do",
    "does", "did", "can", "could", "should", "would", "about", "what", "when",
}


def tokenize(text: str) -> List[str]:
    """Lowercase word tokens, dropping stopwords and boosting simple stems."""
    raw = re.findall(r"[a-z0-9_]+", (text or "").lower())
    tokens: List[str] = []
    for tok in raw:
        if tok in STOPWORDS or len(tok) < 2:
            continue
        tokens.append(_stem(tok))
    return tokens


def _stem(word: str) -> str:
    if len(word) > 4 and word.endswith("ies"):
        return word[:-3] + "y"
    if len(word) > 3 and word.endswith("ing"):
        return word[:-3]
    if len(word) > 3 and word.endswith("ed"):
        return word[:-2]
    if len(word) > 3 and word.endswith("es"):
        return word[:-2]
    if len(word) > 2 and word.endswith("s") and not word.endswith("ss"):
        return word[:-1]
    return word


@dataclass
class RecallHit:
    """A single scored memory result."""

    id: int
    persona_id: str
    content: str
    score: float
    semantic: float
    keyword: float
    importance: float
    created_at: float
    tags: Sequence[str]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "id": self.id,
            "persona_id": self.persona_id,
            "content": self.content,
            "score": round(self.score, 6),
            "semantic": round(self.semantic, 6),
            "keyword": round(self.keyword, 6),
            "importance": self.importance,
            "created_at": self.created_at,
            "tags": list(self.tags),
        }


class SemanticRecall:
    """Hybrid keyword + TF-IDF semantic recall helper for persona memory."""

    def __init__(
        self,
        store: PersonaMemoryStore,
        importance_weight: float = 0.15,
        recency_weight: float = 0.10,
        recency_half_life_days: float = 14.0,
    ) -> None:
        if recency_half_life_days <= 0:
            raise ValueError("recency_half_life_days must be > 0")
        self.store = store
        self.importance_weight = max(0.0, float(importance_weight))
        self.recency_weight = max(0.0, float(recency_weight))
        self.recency_half_life_seconds = float(recency_half_life_days) * 86400.0

    # ---- scoring --------------------------------------------------------
    @staticmethod
    def _term_freq(tokens: Sequence[str]) -> Dict[str, float]:
        tf: Dict[str, float] = {}
        for tok in tokens:
            tf[tok] = tf.get(tok, 0.0) + 1.0
        return tf

    def _idf(self, documents: Sequence[Sequence[str]]) -> Dict[str, float]:
        doc_count = max(1, len(documents))
        df: Dict[str, int] = {}
        for doc in documents:
            for tok in set(doc):
                df[tok] = df.get(tok, 0) + 1
        return {
            tok: math.log((1.0 + doc_count) / (1.0 + count)) + 1.0
            for tok, count in df.items()
        }

    @staticmethod
    def _cosine(q_weights: Dict[str, float], d_weights: Dict[str, float]) -> float:
        if not q_weights or not d_weights:
            return 0.0
        dot = sum(q_weights.get(t, 0.0) * w for t, w in d_weights.items())
        if dot <= 0.0:
            return 0.0
        q_norm = math.sqrt(sum(w * w for w in q_weights.values()))
        d_norm = math.sqrt(sum(w * w for w in d_weights.values()))
        if q_norm == 0.0 or d_norm == 0.0:
            return 0.0
        return dot / (q_norm * d_norm)

    def _recency_factor(self, created_at: float, now: float) -> float:
        age = max(0.0, now - float(created_at))
        if age == 0.0:
            return 1.0
        return math.pow(0.5, age / self.recency_half_life_seconds)

    # ---- primary recall API --------------------------------------------
    def recall(
        self,
        persona_id: str,
        query: str,
        limit: int = 10,
        min_similarity: float = 0.0,
        include_irrelevant: bool = False,
        now: Optional[float] = None,
    ) -> List[RecallHit]:
        """Return the most relevant memories for ``persona_id`` matching ``query``."""
        if not persona_id:
            raise ValueError("persona_id must be non-empty")
        if limit < 1:
            raise ValueError("limit must be >= 1")
        q_tokens = tokenize(query)
        # Fetch a broad candidate set from the persona's isolated memory store.
        rows = self.store.query_memories(persona_id, limit=100000)
        # query_memories orders by importance then recency; keep all rows.
        if not rows:
            return []

        doc_tokens = [tokenize(r["content"]) for r in rows]
        idf = self._idf(doc_tokens)
        q_tf = self._term_freq(q_tokens)
        q_weights = {t: tf * idf.get(t, 1.0) for t, tf in q_tf.items()}

        q_set = set(q_tokens)
        current = float(now if now is not None else time.time())
        hits: List[RecallHit] = []
        for row, tokens in zip(rows, doc_tokens):
            content = row["content"]
            low_content = content.lower()
            # keyword score: exact substring and token overlap coverage
            keyword = 0.0
            if query and query.strip():
                phrase = query.strip().lower()
                if phrase in low_content:
                    keyword = 1.0
                elif q_set:
                    overlap = len(q_set & set(tokens))
                    if overlap:
                        keyword = overlap / len(q_set)
            keyword = min(1.0, keyword)

            if q_weights:
                tf = self._term_freq(tokens)
                d_weights = {t: v * idf.get(t, 1.0) for t, v in tf.items()}
                semantic = self._cosine(q_weights, d_weights)
            else:
                semantic = 0.0

            base = (0.75 * semantic) + (0.25 * keyword)
            if base <= 0.0 and not include_irrelevant:
                continue
            if base < min_similarity and not include_irrelevant:
                continue

            importance = float(row.get("importance", 0.5))
            recency = self._recency_factor(row.get("created_at", current), current)
            score = base + self.importance_weight * importance + self.recency_weight * recency
            hits.append(
                RecallHit(
                    id=int(row["id"]),
                    persona_id=row["persona_id"],
                    content=content,
                    score=score,
                    semantic=semantic,
                    keyword=keyword,
                    importance=importance,
                    created_at=float(row["created_at"]),
                    tags=list(row.get("tags", []) or []),
                )
            )

        hits.sort(key=lambda h: (-h.score, -h.created_at, h.id))
        return hits[:limit]

    def search(
        self,
        persona_id: str,
        query: str,
        limit: int = 10,
        min_similarity: float = 0.0,
        now: Optional[float] = None,
    ) -> List[Dict[str, Any]]:
        """Dictionary serialisation of :meth:`recall` for UI/API consumers."""
        return [
            hit.to_dict()
            for hit in self.recall(
                persona_id, query, limit=limit, min_similarity=min_similarity, now=now
            )
        ]

    def recall_across_cast(
        self,
        persona_ids: Iterable[str],
        query: str,
        limit_per_persona: int = 3,
        now: Optional[float] = None,
    ) -> Dict[str, List[RecallHit]]:
        """Recall from multiple personas without ever mixing their memories."""
        results: Dict[str, List[RecallHit]] = {}
        for pid in persona_ids:
            results[pid] = self.recall(pid, query, limit=limit_per_persona, now=now)
        return results

    def related_memories(
        self,
        persona_id: str,
        memory_id: int,
        limit: int = 5,
    ) -> List[RecallHit]:
        """Find memories semantically close to an existing memory (excluding itself)."""
        if not persona_id:
            raise ValueError("persona_id must be non-empty")
        if limit < 1:
            raise ValueError("limit must be >= 1")
        rows = self.store.query_memories(persona_id, limit=100000)
        seed = next((r for r in rows if int(r["id"]) == int(memory_id)), None)
        if seed is None:
            return []
        seed_text = seed["content"]
        hits = self.recall(
            persona_id, seed_text, limit=len(rows) + 1, include_irrelevant=False
        )
        out = [h for h in hits if h.id != int(memory_id)]
        return out[:limit]

    def summarize(
        self,
        persona_id: str,
        query: str,
        limit: int = 5,
        now: Optional[float] = None,
    ) -> str:
        """Return a short bullet summary of the top recalled memories."""
        hits = self.recall(persona_id, query, limit=limit, now=now)
        if not hits:
            return f"No memories recalled for {persona_id}."
        lines = [f"Recalled {len(hits)} memories for {persona_id} (query: {query!r}):"]
        for hit in hits:
            snippet = hit.content.replace("\n", " ").strip()
            if len(snippet) > 120:
                snippet = snippet[:117] + "..."
            lines.append(f"- [{hit.score:.2f}] {snippet}")
        return "\n".join(lines)


def main() -> int:
    import tempfile
    from pathlib import Path

    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        store = PersonaMemoryStore(Path(tmp) / "mem.db")
        now = time.time()
        store.add_memory("ada", "Design a SQLite schema with WAL mode for the ledger", importance=0.8, created_at=now)
        store.add_memory("ada", "The authentication flow should rotate session tokens", importance=0.7, created_at=now - 3600)
        store.add_memory("ada", "Chocolate cake recipe with buttercream frosting", importance=0.2, created_at=now)
        store.add_memory("rex", "SQLite schema migrations need a version table", importance=0.9, created_at=now)

        recall = SemanticRecall(store)
        hits = recall.recall("ada", "sqlite schema migration", limit=3, now=now)
        assert hits, "expected at least one hit"
        assert "SQLite schema" in hits[0].content
        assert all(h.persona_id == "ada" for h in hits)
        # Isolation: rex's memory never appears in ada's recall, even though it matches best
        assert all("version table" not in h.content for h in hits)
        rex_hits = recall.recall("rex", "sqlite schema", limit=3, now=now)
        assert rex_hits and "version table" in rex_hits[0].content
        # Unrelated query should return nothing by default
        assert recall.recall("ada", "quantum entanglement", limit=3, now=now) == []
        # Related memories exclude the seed itself
        seed_id = hits[0].id
        related = recall.related_memories("ada", seed_id, limit=5)
        assert all(h.id != seed_id for h in related)
        summary = recall.summarize("ada", "sqlite schema", limit=2, now=now)
        assert "Recalled" in summary

    print(TOKEN)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
