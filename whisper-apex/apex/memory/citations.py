"""Verifiable citations for retrieved source chunks (APEX-115).

A citation is emitted only when the quote is an exact slice of the chunk.
The record carries the file path, line span, and SHA-256 of that slice so a
later check can reject a quote that was edited or never in the source.
"""
from __future__ import annotations

import hashlib
import sys
from dataclasses import dataclass
from typing import Optional, Sequence


class CitationError(ValueError):
    pass


@dataclass(frozen=True)
class SourceChunk:
    path: str
    text: str
    start_line: int = 1

    def __post_init__(self) -> None:
        if not str(self.path).strip():
            raise CitationError("path is required")
        if self.start_line < 1:
            raise CitationError("start_line must be >= 1")
        if not isinstance(self.text, str):
            raise CitationError("text must be a string")


def _digest(quote: str) -> str:
    return hashlib.sha256(quote.encode("utf-8")).hexdigest()


def cite(quote: str, chunk: SourceChunk) -> dict:
    if not isinstance(quote, str) or quote == "":
        raise CitationError("quote is empty")
    offset = chunk.text.find(quote)
    if offset < 0:
        raise CitationError("quote is not in the source chunk")
    start = chunk.start_line + chunk.text[:offset].count("\n")
    end = start + quote.count("\n")
    return {
        "path": chunk.path,
        "start_line": start,
        "end_line": end,
        "quote": quote,
        "sha256": _digest(quote),
    }


def verify(citation: dict, chunk: SourceChunk) -> bool:
    required = ("path", "start_line", "end_line", "quote", "sha256")
    if any(key not in citation for key in required):
        return False
    if citation["path"] != chunk.path:
        return False
    if citation["sha256"] != _digest(str(citation["quote"])):
        return False
    try:
        fresh = cite(str(citation["quote"]), chunk)
    except CitationError:
        return False
    return (
        fresh["start_line"] == citation["start_line"]
        and fresh["end_line"] == citation["end_line"]
        and fresh["sha256"] == citation["sha256"]
    )


def _self_test() -> None:
    text = "alpha\nbeta gamma\ndelta\n"
    chunk = SourceChunk("notes/plan.md", text, start_line=10)
    record = cite("beta gamma", chunk)
    assert record["start_line"] == 11
    assert record["end_line"] == 11
    assert verify(record, chunk) is True
    span = cite("beta gamma\ndelta", chunk)
    assert span["start_line"] == 11 and span["end_line"] == 12
    tampered = dict(record)
    tampered["quote"] = "beta gamma!"
    assert verify(tampered, chunk) is False
    try:
        cite("not present", chunk)
        raise AssertionError("missing quote must fail")
    except CitationError:
        pass
    print("APEX_115_OK")


def main(argv: Optional[Sequence[str]] = None) -> int:
    if argv is None and len(sys.argv) == 1:
        _self_test()
        return 0
    raise SystemExit("citations.py runs its self-test with no arguments")


if __name__ == "__main__":
    raise SystemExit(main())
