"""WHISP-355: AI summarization & map-reduce long-document helper (`ai.summarize`)."""

from __future__ import annotations

from typing import Callable, List


def chunk_text(text: str, max_chars: int = 1000) -> List[str]:
    if max_chars < 1:
        raise ValueError("max_chars must be >= 1")
    text = text.strip()
    if not text:
        return []
    return [text[i : i + max_chars] for i in range(0, len(text), max_chars)]


def summarize(
    text: str,
    summarizer: Callable[[str], str] | None = None,
    max_chunk_chars: int = 1000,
) -> str:
    chunks = chunk_text(text, max_chars=max_chunk_chars)
    if not chunks:
        return ""
    fn = summarizer or (lambda s: s.splitlines()[0][:120])
    if len(chunks) == 1:
        return fn(chunks[0])
    partials = [fn(c) for c in chunks]
    combined = "\n".join(partials)
    return fn(combined)
