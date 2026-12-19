"""WHISP-369: Citation-grounded RAG pipeline helper (`ai.rag_answer(query, index)`)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Dict, List, Sequence

from whisper_lang.ai.ranker import rank


@dataclass(frozen=True)
class RagAnswer:
    answer: str
    citations: List[Dict[str, object]]


def rag_answer(
    query: str,
    documents: Sequence[str],
    top_k: int = 2,
    synthesizer: Callable[[str, List[str]], str] | None = None,
) -> RagAnswer:
    if not documents:
        return RagAnswer(answer="", citations=[])

    ranked = rank(query, documents)[:top_k]
    selected_texts = [text for text, _score in ranked]
    citations = [
        {"index": documents.index(text), "score": round(score, 4), "snippet": text[:120]}
        for text, score in ranked
    ]

    if synthesizer is not None:
        ans = synthesizer(query, selected_texts)
    else:
        ans = " ".join(f"[{c['index']}] {c['snippet']}" for c in citations)
    return RagAnswer(answer=ans, citations=citations)
