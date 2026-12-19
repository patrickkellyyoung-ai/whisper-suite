"""WHISP-376: `whisper explain <file.wh>` plain-English code explainer via ATLAS."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Callable, List


def explain_source(source: str, ai_fn: Callable[[str], str] | None = None) -> str:
    if ai_fn is not None:
        return ai_fn(source)
    fns = re.findall(r"^\s*(?:pub\s+)?fn\s+([A-Za-z_][A-Za-z0-9_]*)", source, re.MULTILINE)
    structs = re.findall(r"^\s*(?:pub\s+)?struct\s+([A-Za-z_][A-Za-z0-9_]*)", source, re.MULTILINE)
    parts: List[str] = []
    if structs:
        parts.append("Defines structs: " + ", ".join(structs) + ".")
    if fns:
        parts.append("Defines functions: " + ", ".join(fns) + ".")
    if not parts:
        parts.append(f"Whisper source with {len(source.splitlines())} lines.")
    return " ".join(parts)


def explain_file(file_path: str | Path, ai_fn: Callable[[str], str] | None = None) -> str:
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"File not found: {path}")
    return explain_source(path.read_text(encoding="utf-8"), ai_fn=ai_fn)
