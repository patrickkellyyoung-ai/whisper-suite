"""Read-only lexical retrieval over persisted APEX conversations (APEX-104)."""
from __future__ import annotations

import json
import re
import sqlite3
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

TOKEN_RE = re.compile(r"[\w]+", re.UNICODE)


class RetrievalError(ValueError):
    """Invalid retrieval input or an incompatible conversation database."""


@dataclass(frozen=True)
class RetrievalHit:
    conversation_id: str
    title: str
    message_id: int
    role: str
    content: str
    metadata: dict[str, Any]
    created_at: str
    score: float
    matched_terms: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "conversation_id": self.conversation_id, "title": self.title,
            "message_id": self.message_id, "role": self.role, "content": self.content,
            "metadata": self.metadata, "created_at": self.created_at,
            "score": self.score, "matched_terms": list(self.matched_terms),
        }


def _tokens(value: str) -> list[str]:
    return [token.casefold() for token in TOKEN_RE.findall(value)]


def _lexical_score(query_terms: list[str], title: str, content: str) -> tuple[float, tuple[str, ...]]:
    """Compute deterministic title-aware TF and exact-phrase relevance."""
    if not query_terms:
        return 0.0, ()
    title_terms = _tokens(title)
    body_terms = _tokens(content)
    title_counts: dict[str, int] = {}
    body_counts: dict[str, int] = {}
    for term in title_terms:
        title_counts[term] = title_counts.get(term, 0) + 1
    for term in body_terms:
        body_counts[term] = body_counts.get(term, 0) + 1
    unique = list(dict.fromkeys(query_terms))
    matched = tuple(term for term in unique if title_counts.get(term, 0) + body_counts.get(term, 0))
    if not matched:
        return 0.0, ()
    score = sum(3.0 * min(title_counts.get(term, 0), 2)
                + min(body_counts.get(term, 0), 4) for term in unique)
    normalized_query = " ".join(query_terms)
    if normalized_query and normalized_query in " ".join(title_terms):
        score += 4.0
    if normalized_query and normalized_query in " ".join(body_terms):
        score += 2.0
    return score, matched


class ConversationRetriever:
    """Search conversation messages without mutating the SQLite store."""

    def __init__(self, db_path: str | Path, *, timeout_s: float = 5.0):
        self.db_path = str(db_path)
        self.timeout_s = float(timeout_s)
        if self.timeout_s <= 0:
            raise ValueError("timeout_s must be positive")

    def _connect_readonly(self) -> sqlite3.Connection:
        path = Path(self.db_path).expanduser().resolve()
        if not path.is_file():
            raise RetrievalError(f"conversation database does not exist: {path}")
        conn = sqlite3.connect(f"file:{path.as_posix()}?mode=ro", uri=True,
                               timeout=self.timeout_s)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA query_only=ON")
        return conn

    def search(self, query: str, *, conversation_id: str | None = None,
               roles: Iterable[str] | None = None, after: str | None = None,
               before: str | None = None, limit: int = 10) -> list[RetrievalHit]:
        """Return the best matching messages with stable relevance ordering.

        `after` and `before` are inclusive/exclusive ISO-8601 UTC text bounds
        matching the store's sortable `...Z` timestamps. All SQL values are
        parameterized. Empty or punctuation-only queries return no results.
        """
        if not isinstance(query, str):
            raise RetrievalError("query must be text")
        if isinstance(limit, bool) or not isinstance(limit, int) or limit < 1:
            raise RetrievalError("limit must be a positive integer")
        query_terms = _tokens(query)
        if not query_terms:
            return []
        filters: list[str] = []
        params: list[Any] = []
        if conversation_id is not None:
            if not str(conversation_id).strip():
                raise RetrievalError("conversation_id must not be empty")
            filters.append("m.conversation_id = ?")
            params.append(str(conversation_id))
        role_values = tuple(dict.fromkeys(str(role).strip().casefold()
                                          for role in (roles or ()) if str(role).strip()))
        if role_values:
            filters.append("lower(m.role) IN (" + ",".join("?" for _ in role_values) + ")")
            params.extend(role_values)
        if after is not None:
            filters.append("m.created_at >= ?")
            params.append(str(after))
        if before is not None:
            filters.append("m.created_at < ?")
            params.append(str(before))
        where = " WHERE " + " AND ".join(filters) if filters else ""
        sql = ("SELECT m.id, m.conversation_id, m.role, m.content, m.metadata_json, "
               "m.created_at, c.title FROM messages AS m JOIN conversations AS c "
               "ON c.id = m.conversation_id" + where)
        with closing(self._connect_readonly()) as conn:
            try:
                rows = conn.execute(sql, params).fetchall()
            except sqlite3.Error as exc:
                raise RetrievalError(f"cannot search conversation database: {exc}") from exc
        hits: list[RetrievalHit] = []
        for row in rows:
            content = str(row["content"])
            title = str(row["title"])
            score, matched = _lexical_score(query_terms, title, content)
            if score <= 0:
                continue
            try:
                metadata = json.loads(row["metadata_json"] or "{}")
            except (TypeError, json.JSONDecodeError):
                metadata = {}
            if not isinstance(metadata, dict):
                metadata = {}
            hits.append(RetrievalHit(
                conversation_id=str(row["conversation_id"]), title=title,
                message_id=int(row["id"]), role=str(row["role"]), content=content,
                metadata=metadata, created_at=str(row["created_at"]),
                score=score, matched_terms=matched,
            ))
        hits.sort(key=lambda hit: (-hit.score, hit.created_at, hit.message_id))
        return hits[:limit]

    def search_dicts(self, query: str, **kwargs: Any) -> list[dict[str, Any]]:
        """JSON-friendly search result helper."""
        return [hit.to_dict() for hit in self.search(query, **kwargs)]


__all__ = ["RetrievalError", "RetrievalHit", "ConversationRetriever"]


def main() -> int:
    score, terms = _lexical_score(["persistent", "memory"], "Memory notes",
                                  "Persistent conversation memory retrieval")
    if score <= 0 or terms != ("persistent", "memory"):
        raise RuntimeError("conversation retrieval scoring smoke check failed")
    print("APEX-104_CONVERSATION_RETRIEVAL_OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
