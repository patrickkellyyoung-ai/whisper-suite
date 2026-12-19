"""WHISP-582: Built-in `std.pdf_text` lightweight text/metadata extractor."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Dict


def extract_pdf_text(file_path: str | Path) -> str:
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"PDF not found: {path}")
    raw = path.read_bytes().decode("latin-1", errors="ignore")
    parts = re.findall(r"\(([^()]{1,})\)", raw)
    return " ".join(parts).strip()


def extract_pdf_metadata(file_path: str | Path) -> Dict[str, str]:
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"PDF not found: {path}")
    raw = path.read_bytes().decode("latin-1", errors="ignore")
    meta: Dict[str, str] = {}
    for key in ("Title", "Author", "Creator", "Producer"):
        m = re.search(rf"/{key}\s*\(([^)]*)\)", raw)
        if m:
            meta[key.lower()] = m.group(1)
    return meta
