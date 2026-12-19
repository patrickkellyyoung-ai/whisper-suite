"""Export an explicit set of APEX session data as a portable ZIP."""
from __future__ import annotations

import hashlib
import json
import os
import sys
import tempfile
from dataclasses import asdict
from pathlib import Path
from typing import Any, Mapping, Sequence
from zipfile import ZIP_DEFLATED, ZipFile

if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from apex.contracts import ChatMessage


def _json(value: Any) -> bytes:
    return (json.dumps(value, ensure_ascii=False, allow_nan=False, sort_keys=True, indent=2)
            + "\n").encode("utf-8")


def export_session(
    destination: Path,
    session_id: str,
    transcript: Sequence[ChatMessage],
    diffs: Sequence[str],
    receipts: Sequence[Mapping[str, Any]],
) -> Path:
    """Write a versioned archive atomically, without scanning session directories.

    The manifest records SHA-256 digests for integrity checking, not authenticity.
    """
    if not session_id.strip():
        raise ValueError("A nonempty session ID is required")
    if destination.suffix.lower() != ".zip":
        raise ValueError("Session export destination must end in .zip")
    entries = {"transcript.json": _json([asdict(message) for message in transcript])}
    for index, diff in enumerate(diffs, 1):
        entries[f"diffs/{index:04d}.patch"] = diff.encode("utf-8")
    for index, receipt in enumerate(receipts, 1):
        entries[f"receipts/{index:04d}.json"] = _json(dict(receipt))
    manifest = {
        "format": "whisper-apex-session",
        "version": 1,
        "session_id": session_id,
        "files": {name: hashlib.sha256(data).hexdigest() for name, data in entries.items()},
    }

    pending = None
    try:
        with tempfile.NamedTemporaryFile(dir=destination.parent, delete=False) as handle:
            pending = Path(handle.name)
        with ZipFile(pending, "w", compression=ZIP_DEFLATED) as archive:
            archive.writestr("manifest.json", _json(manifest))
            for name, data in entries.items():
                archive.writestr(name, data)
        os.replace(pending, destination)
    finally:
        if pending is not None:
            pending.unlink(missing_ok=True)
    return destination


def main() -> int:
    import pytest

    tests = Path(__file__).with_name("test_apex2_108_session_export.py")
    result = pytest.main([str(tests), "-q", "-p", "no:cacheprovider"])
    if result == pytest.ExitCode.OK:
        print("APEX2-108-R2 SESSION EXPORT PASSED")
    return int(result)


if __name__ == "__main__":
    raise SystemExit(main())
