"""APEX-115: citations match a real slice of the source and reject edits."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from apex.memory.citations import CitationError, SourceChunk, cite, verify


SOURCE = "\n".join([
    "def gate(command):",
    "    if command.startswith('rm -rf /'):",
    "        raise CommandBlocked(command)",
    "    return runner(command)",
    "",
])


def test_citation_uses_exact_lines_and_hash():
    chunk = SourceChunk("apex/tools/cmd_policy.py", SOURCE, start_line=40)
    record = cite("        raise CommandBlocked(command)", chunk)
    assert record["path"] == "apex/tools/cmd_policy.py"
    assert record["start_line"] == 42
    assert record["end_line"] == 42
    assert len(record["sha256"]) == 64
    assert verify(record, chunk) is True
    multiline = cite("    if command.startswith('rm -rf /'):\n        raise CommandBlocked(command)", chunk)
    assert multiline["start_line"] == 41
    assert multiline["end_line"] == 42
    assert verify(multiline, chunk) is True


def test_missing_or_edited_quotes_do_not_verify():
    chunk = SourceChunk("apex/tools/cmd_policy.py", SOURCE, start_line=1)
    try:
        cite("return runner(missing)", chunk)
        raise AssertionError("a quote that is not in the file must fail")
    except CitationError as exc:
        assert "not in the source" in str(exc)
    record = cite("def gate(command):", chunk)
    edited = dict(record)
    edited["quote"] = "def gate(command, unsafe):"
    assert verify(edited, chunk) is False
    shifted = dict(record)
    shifted["start_line"] = 9
    assert verify(shifted, chunk) is False
    try:
        cite("", chunk)
        raise AssertionError("an empty quote must fail")
    except CitationError as exc:
        assert "empty" in str(exc)
