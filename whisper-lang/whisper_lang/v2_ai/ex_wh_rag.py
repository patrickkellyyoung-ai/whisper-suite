"""Run the Whisper local semantic-search and optional grounded-answer example."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import TypedDict

if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from whisper_lang.vm.full_runtime import WhisperRuntimeError, run_whisper_program

_PROGRAM = Path(__file__).with_name("semantic_search.wh")
_MAX_CORPUS_BYTES = 2 * 1024 * 1024


class Document(TypedDict):
    id: str
    text: str


def load_corpus(path: Path) -> list[Document]:
    with path.open("rb") as stream:
        content = stream.read(_MAX_CORPUS_BYTES + 1)
    if len(content) > _MAX_CORPUS_BYTES:
        raise ValueError("Corpus JSON exceeds 2 MiB")
    data = json.loads(content)
    if not isinstance(data, list) or not data:
        raise ValueError("Expected a nonempty JSON array of {id, text} documents")
    documents: list[Document] = []
    ids: set[str] = set()
    for row in data:
        if not isinstance(row, dict):
            raise ValueError("Corpus document must be an object")
        key, text = row.get("id"), row.get("text")
        if not isinstance(key, str) or not key or not isinstance(text, str) or not text.strip():
            raise ValueError("Corpus documents require nonempty string id and text")
        if key in ids:
            raise ValueError(f"Duplicate corpus id {key!r}")
        ids.add(key)
        documents.append({"id": key, "text": text})
    return documents


def run_search(
    corpus: Path, query: str, embedding_model: str, *, top_k: int = 3, answer_model: str | None = None,
) -> dict[str, object]:
    if not query.strip():
        raise ValueError("Search query must not be empty")
    if top_k < 1:
        raise ValueError("top_k must be positive")
    result, _, _ = run_whisper_program(_PROGRAM.read_text(encoding="utf-8"), source_path=_PROGRAM, extra_env={
        "documents": load_corpus(corpus), "query": query, "embedding_model": embedding_model,
        "top_k": top_k, "answer_model": answer_model,
    })
    if not isinstance(result, dict):
        raise RuntimeError("Whisper semantic search returned an invalid result")
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("corpus", nargs="?", type=Path, help="local JSON file containing {id, text} objects")
    parser.add_argument("query", nargs="?")
    parser.add_argument("--model", help="ATLAS embedding model")
    parser.add_argument("--top", type=int, default=3)
    parser.add_argument("--answer-model", help="optional ATLAS text model for a cited answer")
    if argv is None and len(sys.argv) == 1:
        import pytest

        tests = Path(__file__).with_name("test_whisp2_024_ex_wh_rag.py")
        result = pytest.main([str(tests), "-q", "-p", "no:cacheprovider"])
        if result == pytest.ExitCode.OK:
            print("WHISP2-024-R2 WHISPER RAG PASSED")
        return int(result)
    args = parser.parse_args(argv)
    if args.corpus is None or args.query is None or not args.model:
        parser.error("corpus, query, and --model are required")
    try:
        result = run_search(args.corpus, args.query, args.model, top_k=args.top, answer_model=args.answer_model)
    except (OSError, ValueError, WhisperRuntimeError) as exc:
        parser.exit(1, f"Semantic search failed: {exc}\n")
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
