"""Project context retrieval that returns the source ref with every hit."""
from __future__ import annotations

from apex.contracts import ApexError
from apex.memory.chunker import Chunk, chunk_text


class ProjectRetriever:
    def __init__(self) -> None:
        self._chunks: list[Chunk] = []

    def index_text(self, source_id: str, text: str, *, size: int = 240) -> list[str]:
        chunks = chunk_text(source_id, text, size=size)
        self._chunks.extend(chunks)
        return [chunk.ref for chunk in chunks]

    def retrieve(self, query: str, *, limit: int = 5) -> list[dict]:
        terms = [part.lower() for part in query.split() if part.strip()]
        if not terms:
            raise ApexError("malformed", "query needs at least one term")
        if limit < 1:
            raise ApexError("malformed", "limit must be positive")
        scored: list[tuple[int, Chunk]] = []
        for chunk in self._chunks:
            hay = chunk.text.lower()
            hits = sum(1 for term in terms if term in hay)
            if hits:
                scored.append((hits, chunk))
        scored.sort(key=lambda item: (-item[0], item[1].source_id, item[1].index))
        out = []
        for hits, chunk in scored[:limit]:
            out.append({
                "ref": chunk.ref,
                "source_id": chunk.source_id,
                "text": chunk.text,
                "score": hits,
                "start": chunk.start,
            })
        return out

    def resolve(self, ref: str) -> str:
        for chunk in self._chunks:
            if chunk.ref == ref:
                return chunk.text
        raise ApexError("missing", ref)
