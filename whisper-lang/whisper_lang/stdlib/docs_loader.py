"""WHISP-367: Local PDF/TXT/MD document loader for AI pipelines (`std.docs`)."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import List


@dataclass(frozen=True)
class LoadedDocument:
    path: str
    kind: str
    text: str


def _extract_pdf_text_fallback(raw: bytes) -> str:
    # Extract printable ASCII runs / text streams cleanly without external dependencies
    decoded = raw.decode("latin-1", errors="ignore")
    parts = re.findall(r"\(([^()]{2,})\)", decoded)
    if parts:
        return " ".join(parts)
    return "".join(ch if 32 <= ord(ch) < 127 or ch in "\r\n\t" else " " for ch in decoded).strip()


def load_document(file_path: str | Path) -> LoadedDocument:
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"Document not found: {path}")
    ext = path.suffix.lower()
    if ext in (".txt", ".md", ".wh"):
        return LoadedDocument(path=str(path), kind=ext.lstrip("."), text=path.read_text(encoding="utf-8"))
    if ext == ".pdf":
        return LoadedDocument(path=str(path), kind="pdf", text=_extract_pdf_text_fallback(path.read_bytes()))
    raise ValueError(f"Unsupported document extension: {ext}")


def load_directory(dir_path: str | Path) -> List[LoadedDocument]:
    root = Path(dir_path)
    docs: List[LoadedDocument] = []
    for p in sorted(root.iterdir()):
        if p.is_file() and p.suffix.lower() in (".txt", ".md", ".pdf", ".wh"):
            docs.append(load_document(p))
    return docs
