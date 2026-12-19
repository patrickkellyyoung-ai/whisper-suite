"""MCP tool result truncation and artifact spill-to-disk handler.

Large tool results (for example a 5 MB file read or a big JSON dump) must not be
pushed into the model context in full. This module:

* measures a tool result's text payload in UTF-8 bytes;
* if it fits within `inline_limit`, returns it unchanged;
* otherwise writes the full payload to a spill directory under a content-hash
  file name (so identical results are stored once), and returns a truncated
  preview that is cut on a UTF-8 character boundary and points at the artifact.

Deliverable: whisper_apex/apex/mcp_client/result_spiller.py
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
import tempfile
from dataclasses import dataclass
from typing import Any, Optional

DEFAULT_INLINE_LIMIT = 16 * 1024  # bytes of text returned inline
DEFAULT_PREVIEW_BYTES = 2 * 1024  # bytes of head kept in the preview


@dataclass(frozen=True)
class SpilledResult:
    """Outcome of spilling one tool result."""

    inline_text: str
    spilled: bool
    artifact_path: Optional[str]
    total_bytes: int
    sha256: str
    truncated_bytes: int


def _utf8_prefix(text: str, max_bytes: int) -> str:
    """Longest prefix of `text` whose UTF-8 encoding is <= max_bytes."""
    if max_bytes <= 0:
        return ""
    data = text.encode("utf-8")
    if len(data) <= max_bytes:
        return text
    cut = data[:max_bytes]
    # Back off any partial multi-byte sequence at the end.
    while cut:
        try:
            return cut.decode("utf-8")
        except UnicodeDecodeError:
            cut = cut[:-1]
    return ""


def _payload_text(result: Any) -> str:
    """Normalise a tool result to the text that gets measured and stored."""
    if isinstance(result, str):
        return result
    try:
        return json.dumps(result, ensure_ascii=False, sort_keys=True, indent=2)
    except (TypeError, ValueError) as exc:
        raise TypeError(f"tool result is not JSON-serialisable: {exc}") from exc


class ResultSpiller:
    """Caps inline tool output and stores overflow as content-addressed artifacts."""

    def __init__(
        self,
        spill_dir: Optional[str] = None,
        *,
        inline_limit: int = DEFAULT_INLINE_LIMIT,
        preview_bytes: int = DEFAULT_PREVIEW_BYTES,
    ):
        if inline_limit < 0 or preview_bytes < 0:
            raise ValueError("limits must be non-negative")
        if preview_bytes > inline_limit:
            raise ValueError("preview_bytes cannot exceed inline_limit")
        self.spill_dir = spill_dir or os.path.join(tempfile.gettempdir(), "apex_spill")
        self.inline_limit = inline_limit
        self.preview_bytes = preview_bytes

    def spill(self, result: Any) -> SpilledResult:
        text = _payload_text(result)
        data = text.encode("utf-8")
        digest = hashlib.sha256(data).hexdigest()
        total = len(data)

        if total <= self.inline_limit:
            return SpilledResult(text, False, None, total, digest, 0)

        os.makedirs(self.spill_dir, exist_ok=True)
        path = os.path.join(self.spill_dir, f"{digest}.txt")
        if not os.path.exists(path) or os.path.getsize(path) != total:
            tmp = path + ".tmp"
            with open(tmp, "wb") as fh:
                fh.write(data)
            os.replace(tmp, path)

        head = _utf8_prefix(text, self.preview_bytes)
        shown = len(head.encode("utf-8"))
        notice = (
            f"\n\n[truncated: showing first {shown} of {total} bytes; "
            f"full result spilled to {path} (sha256 {digest})]"
        )
        return SpilledResult(head + notice, True, path, total, digest, total - shown)


def verify_artifact(path: str, expected_sha256: str) -> bool:
    """True if the spilled artifact on disk still matches its content hash."""
    if not os.path.isfile(path):
        return False
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest() == expected_sha256


def main() -> int:
    import shutil

    spill_dir = os.path.join(tempfile.mkdtemp(prefix="spiller_selftest_"))
    try:
        spiller = ResultSpiller(spill_dir, inline_limit=64, preview_bytes=16)
        small = spiller.spill("short result")
        assert not small.spilled and small.inline_text == "short result"

        big = "é" * 100  # 200 bytes, multi-byte characters
        out = spiller.spill(big)
        assert out.spilled and out.artifact_path and os.path.isfile(out.artifact_path)
        assert verify_artifact(out.artifact_path, out.sha256)
        with open(out.artifact_path, encoding="utf-8") as fh:
            assert fh.read() == big
        assert out.total_bytes == 200
        assert "truncated" in out.inline_text
        print("RESULT_SPILLER_SELFTEST: PASS")
        return 0
    finally:
        shutil.rmtree(spill_dir, ignore_errors=True)


if __name__ == "__main__":
    sys.exit(main())
