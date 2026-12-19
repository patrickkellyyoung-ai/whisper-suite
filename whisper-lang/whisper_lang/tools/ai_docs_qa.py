"""WHISP-382: `whisper ask "how do I..."` offline Whisper docs Q&A helper."""

from __future__ import annotations

from pathlib import Path
from typing import List

from whisper_lang.ai.rag_helper import rag_answer


def answer_docs_question(question: str, docs_dir: str | Path | None = None) -> str:
    root = Path(docs_dir) if docs_dir else Path(__file__).resolve().parent.parent.parent / "docs"
    snippets: List[str] = []
    if root.exists():
        for p in sorted(root.glob("*.md")):
            text = p.read_text(encoding="utf-8", errors="ignore")
            for section in text.split("\n## "):
                s = section.strip()
                if s:
                    snippets.append(f"{p.name}: {s[:300]}")
    if not snippets:
        return "No local Whisper docs found."
    res = rag_answer(question, snippets, top_k=2)
    return res.answer
