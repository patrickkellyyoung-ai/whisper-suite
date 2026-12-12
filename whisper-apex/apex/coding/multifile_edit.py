"""Atomic multi-file change coordinator with all-or-nothing rollback."""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence


class MultiFileEditError(RuntimeError):
    """Raised when a multi-file edit fails and is rolled back."""


@dataclass(frozen=True)
class FileEdit:
    path: str
    content: str
    encoding: str = "utf-8"


def apply_multifile_edits(edits: Sequence[FileEdit]) -> List[str]:
    """Stage and commit edits across multiple files with all-or-nothing rollback on failure."""
    snapshots: Dict[str, Optional[bytes]] = {}
    for edit in edits:
        p = os.path.abspath(edit.path)
        if p not in snapshots:
            if os.path.isfile(p):
                with open(p, "rb") as f:
                    snapshots[p] = f.read()
            else:
                snapshots[p] = None

    applied: List[str] = []
    try:
        for edit in edits:
            p = os.path.abspath(edit.path)
            parent = os.path.dirname(p)
            if parent:
                os.makedirs(parent, exist_ok=True)
            with open(p, "w", encoding=edit.encoding) as f:
                f.write(edit.content)
            applied.append(p)
        return applied
    except Exception as exc:
        # Roll back in reverse order
        for p in reversed(applied):
            orig = snapshots.get(p)
            try:
                if orig is None:
                    if os.path.isfile(p):
                        os.remove(p)
                else:
                    with open(p, "wb") as f:
                        f.write(orig)
            except OSError:
                pass
        raise MultiFileEditError(f"Multi-file edit failed and rolled back: {exc}") from exc
