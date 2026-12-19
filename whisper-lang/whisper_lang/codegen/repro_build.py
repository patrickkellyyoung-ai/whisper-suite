"""WHISP-266: Native `.exe` deterministic reproducible builds."""
from __future__ import annotations

import hashlib
import re
from pathlib import Path

_ABS_WIN_RE = re.compile(r"[A-Za-z]:\\[^\s\"']+")
_ABS_POSIX_RE = re.compile(r"/(?:Users|home|tmp|var)/[^\s\"']+")
_TIMESTAMP_RE = re.compile(r"\b\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}:\d{2}(?:\.\d+)?Z?\b")


def normalize_codegen_text(text: str, project_root: Path | None = None) -> str:
    """Strip/normalize absolute paths and timestamps for deterministic reproducible builds."""
    out = text
    if project_root is not None:
        root_str = str(project_root).replace("\\", "/")
        out = out.replace(str(project_root), "<ROOT>").replace(root_str, "<ROOT>")
    out = _ABS_WIN_RE.sub(lambda m: "<PATH>/" + Path(m.group(0)).name, out)
    out = _ABS_POSIX_RE.sub(lambda m: "<PATH>/" + Path(m.group(0)).name, out)
    out = _TIMESTAMP_RE.sub("<EPOCH>", out)
    return out


def deterministic_codegen_hash(text: str, project_root: Path | None = None) -> str:
    norm = normalize_codegen_text(text, project_root=project_root)
    return hashlib.sha256(norm.encode("utf-8")).hexdigest()
