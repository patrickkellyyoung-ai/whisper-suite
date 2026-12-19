"""Durable, cooperatively locked JSONL audit records with SHA-256 chaining."""
from __future__ import annotations

import sys

if __package__ in (None, ""):
    sys.path.pop(0)
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import hashlib
import json
import re
from contextlib import closing
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path

from whisper_lang.stdlib.jsonl_lib import JsonlError, iter_records, write_records
from whisper_lang.stdlib.state_lib import StateStore

__all__ = ["AuditLog", "AuditError", "AuditRecord", "AuditReport", "append", "verify"]
_GENESIS = "0" * 64
_HASH = re.compile(r"[0-9a-f]{64}\Z")
_FIELDS = {"sequence", "timestamp", "event", "previous_hash", "hash"}


class AuditError(ValueError):
    def __init__(self, code: str, message: str, *, line_number: int | None = None):
        self.code, self.line_number = code, line_number
        super().__init__(message)


def _canonical(value: object) -> bytes:
    try:
        return json.dumps(value, ensure_ascii=False, sort_keys=True,
                          separators=(",", ":"), allow_nan=False).encode("utf-8")
    except (TypeError, ValueError) as error:
        raise AuditError("INVALID_EVENT", "audit data must be finite UTF-8 JSON") from error


def _event_snapshot(event: dict) -> str:
    if not isinstance(event, dict) or not all(isinstance(key, str) for key in event):
        raise AuditError("INVALID_EVENT", "event must be a dict with string keys")
    return _canonical(event).decode("utf-8")


@dataclass(frozen=True)
class AuditRecord:
    sequence: int
    timestamp: str
    event_json: str
    previous_hash: str
    hash: str

    @property
    def event(self) -> dict:
        return json.loads(self.event_json)

    def as_dict(self) -> dict:
        return {"sequence": self.sequence, "timestamp": self.timestamp,
                "event": self.event, "previous_hash": self.previous_hash,
                "hash": self.hash}


@dataclass(frozen=True)
class AuditReport:
    count: int
    tip: str


def _decode(raw: object, sequence: int, previous_hash: str) -> AuditRecord:
    if not isinstance(raw, dict) or set(raw) != _FIELDS:
        raise AuditError("INVALID_RECORD", "invalid audit record fields", line_number=sequence)
    if type(raw["sequence"]) is not int or raw["sequence"] != sequence:
        raise AuditError("SEQUENCE_MISMATCH", "audit records reordered or removed", line_number=sequence)
    if raw["previous_hash"] != previous_hash:
        raise AuditError("CHAIN_MISMATCH", "previous record hash does not match", line_number=sequence)
    digest, timestamp = raw["hash"], raw["timestamp"]
    if not isinstance(digest, str) or not _HASH.fullmatch(digest):
        raise AuditError("INVALID_RECORD", "invalid SHA-256 hash", line_number=sequence)
    try:
        if not isinstance(timestamp, str) or not timestamp.endswith("Z"):
            raise ValueError("timestamp must be UTC")
        instant = datetime.fromisoformat(timestamp[:-1] + "+00:00")
        if instant.utcoffset() != timedelta(0):
            raise ValueError("timestamp must be UTC")
        event_json = _event_snapshot(raw["event"])
    except (ValueError, TypeError) as error:
        raise AuditError("INVALID_RECORD", "invalid UTC timestamp or event",
                         line_number=sequence) from error
    body = {key: value for key, value in raw.items() if key != "hash"}
    actual = hashlib.sha256(_canonical(body)).hexdigest()
    if actual != digest:
        raise AuditError("HASH_MISMATCH", "audit record content changed", line_number=sequence)
    return AuditRecord(sequence, timestamp, event_json, previous_hash, digest)


class AuditLog:
    """Hash canonical JSON semantics, not incidental whitespace.

    Each append verifies the existing chain before writing one fsynced record.
    Cooperating instances/processes share the state library's sidecar lock.
    A failed/partial I/O write is not silently repaired; verification rejects it.
    SHA-256 is unkeyed: independently retain a trusted count/tip to detect tail
    truncation or an attacker rewriting and rehashing the complete history.
    Append scans existing records, so its cost grows linearly with log length.
    """

    def __init__(self, path: Path | str, *, max_line_bytes: int = 1_048_576):
        if type(max_line_bytes) is not int or max_line_bytes < 1:
            raise AuditError("INVALID_INPUT", "max_line_bytes must be a positive integer")
        self.path = Path(path).resolve()
        self.max_line_bytes = max_line_bytes
        # Reuse the existing process-lock protocol without reading/writing JSON state.
        self._guard = StateStore(self.path)

    def _scan(self) -> AuditReport:
        count, tip = 0, _GENESIS
        if self.path.exists():
            try:
                with closing(iter_records(self.path, skip_blank=False,
                                          max_line_bytes=self.max_line_bytes)) as rows:
                    for count, raw in enumerate(rows, 1):
                        record = _decode(raw, count, tip)
                        tip = record.hash
            except JsonlError as error:
                raise AuditError("CORRUPT_LOG", str(error),
                                 line_number=error.line_number) from error
        return AuditReport(count, tip)

    def verify(self, *, expected_count: int | None = None,
               expected_tip: str | None = None) -> AuditReport:
        if expected_count is not None and (type(expected_count) is not int or expected_count < 0):
            raise AuditError("INVALID_INPUT", "expected_count must be a nonnegative integer")
        if expected_tip is not None and (not isinstance(expected_tip, str) or not _HASH.fullmatch(expected_tip)):
            raise AuditError("INVALID_INPUT", "expected_tip must be a lowercase SHA-256 hash")
        with self._guard._locked():
            report = self._scan()
            if ((expected_count is not None and report.count != expected_count)
                    or (expected_tip is not None and report.tip != expected_tip)):
                raise AuditError("ANCHOR_MISMATCH", "log differs from the independently trusted anchor")
            return report

    def append(self, event: dict) -> AuditRecord:
        event_json = _event_snapshot(event)
        with self._guard._locked():
            report = self._scan()
            timestamp = datetime.now(timezone.utc).isoformat(timespec="microseconds").replace("+00:00", "Z")
            body = {"sequence": report.count + 1, "timestamp": timestamp,
                    "event": json.loads(event_json), "previous_hash": report.tip}
            digest = hashlib.sha256(_canonical(body)).hexdigest()
            record = AuditRecord(report.count + 1, timestamp, event_json, report.tip, digest)
            raw = record.as_dict()
            if len(_canonical(raw)) + 1 > self.max_line_bytes:
                raise AuditError("ENTRY_TOO_LARGE", "encoded record exceeds max_line_bytes")
            write_records(self.path, [raw], append=True, max_line_bytes=self.max_line_bytes)
            return record


def append(path: Path | str, event: dict, *, max_line_bytes: int = 1_048_576) -> AuditRecord:
    return AuditLog(path, max_line_bytes=max_line_bytes).append(event)


def verify(path: Path | str, *, expected_count: int | None = None,
           expected_tip: str | None = None, max_line_bytes: int = 1_048_576) -> AuditReport:
    return AuditLog(path, max_line_bytes=max_line_bytes).verify(
        expected_count=expected_count, expected_tip=expected_tip)


def main() -> int:
    import pytest

    root = Path(__file__).resolve().parents[2]
    result = pytest.main([str(root / "tests" / "v03" / "test_whisp_463_audit_log.py"), "-q"])
    if result == 0:
        print("WHISP_463_OK")
    return result


if __name__ == "__main__":
    raise SystemExit(main())
