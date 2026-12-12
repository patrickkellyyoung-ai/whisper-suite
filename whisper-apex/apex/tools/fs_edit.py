"""APEX-028: Targeted file editing tool with conflict/hash detection."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Optional


class EditConflictError(RuntimeError):
    """Raised when expected file hash or target text does not match."""


@dataclass(frozen=True)
class EditResult:
    path: str
    old_sha256: str
    new_sha256: str
    replacements: int


def file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def apply_targeted_edit(
    path: str | Path,
    target: str,
    replacement: str,
    *,
    expected_sha256: Optional[str] = None,
    allow_multiple: bool = False,
) -> EditResult:
    """Apply an exact targeted replacement, verifying optional SHA-256 and preserving unrelated lines."""
    p = Path(path)
    if not p.exists() or not p.is_file():
        raise FileNotFoundError(f"Target file does not exist: {p}")

    raw_bytes = p.read_bytes()
    old_hash = hashlib.sha256(raw_bytes).hexdigest()
    if expected_sha256 is not None and old_hash != expected_sha256:
        raise EditConflictError(
            f"Stale file hash for {p}: expected {expected_sha256}, actual {old_hash}"
        )

    text = raw_bytes.decode("utf-8")
    count = text.count(target)
    if count == 0:
        raise EditConflictError(f"Target snippet not found in {p}")
    if count > 1 and not allow_multiple:
        raise EditConflictError(f"Target snippet matched {count} times in {p}; expected unique match")

    updated = text.replace(target, replacement) if allow_multiple else text.replace(target, replacement, 1)
    new_bytes = updated.encode("utf-8")
    p.write_bytes(new_bytes)
    new_hash = hashlib.sha256(new_bytes).hexdigest()

    return EditResult(
        path=str(p.resolve()),
        old_sha256=old_hash,
        new_sha256=new_hash,
        replacements=count if allow_multiple else 1,
    )
