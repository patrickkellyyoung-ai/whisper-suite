"""WHISP-112: LSP go-to-definition, references & formatting."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import List, Optional


@dataclass(frozen=True)
class Location:
    uri: str
    line: int  # 1-based
    col: int   # 1-based


def goto_definition(uri: str, source: str, symbol: str) -> Optional[Location]:
    """Implement `textDocument/definition` jumping to exact symbol definition line/col."""
    pat = re.compile(rf"^\s*(?:fn|type|let|var)\s+({re.escape(symbol)})\b")
    for line_no, raw in enumerate(source.splitlines(), start=1):
        m = pat.match(raw)
        if m:
            return Location(uri=uri, line=line_no, col=m.start(1) + 1)
    return None


def find_references(uri: str, source: str, symbol: str) -> List[Location]:
    """Implement `textDocument/references` across the document."""
    pat = re.compile(rf"\b{re.escape(symbol)}\b")
    locs: List[Location] = []
    for line_no, raw in enumerate(source.splitlines(), start=1):
        for m in pat.finditer(raw):
            locs.append(Location(uri=uri, line=line_no, col=m.start() + 1))
    return locs


def format_document(source: str) -> str:
    """Implement `textDocument/formatting` (strip trailing whitespace, ensure single trailing newline)."""
    lines = [line.rstrip() for line in source.splitlines()]
    return "\n".join(lines).rstrip("\n") + "\n"
