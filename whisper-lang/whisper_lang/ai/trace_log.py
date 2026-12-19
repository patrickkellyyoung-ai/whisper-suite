"""Durable JSONL traces for AI prompts, tool calls and execution timings.

The recorder is intentionally provider-neutral. Each event is a versioned JSON
object with a monotonically increasing sequence number, a trace id and a
nanosecond timestamp. Appends are serialized between threads in this process,
flushed and fsynced before success is reported. Readers validate every line;
truncated, reordered or malformed records are surfaced with their line number.
"""

from __future__ import annotations

import json
import math
import os
import threading
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterator, Mapping

__all__ = [
    "PASS_TOKEN", "TraceError", "TraceEvent", "TraceRecorder", "read_trace",
]

PASS_TOKEN = "WHISP-371 PASS"
SCHEMA_VERSION = 1
DEFAULT_MAX_EVENT_BYTES = 1_048_576


class TraceError(ValueError):
    """Invalid event, invalid trace stream or failed recorder operation."""

    def __init__(self, code: str, message: str, *, line_number: int | None = None) -> None:
        self.code = code
        self.line_number = line_number
        super().__init__(message)


@dataclass(frozen=True)
class TraceEvent:
    sequence: int
    timestamp_ns: int
    trace_id: str
    kind: str
    data: Mapping[str, Any]
    schema_version: int = SCHEMA_VERSION

    def as_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "sequence": self.sequence,
            "timestamp_ns": self.timestamp_ns,
            "trace_id": self.trace_id,
            "kind": self.kind,
            "data": dict(self.data),
        }


def _validate_json(value: Any, *, depth: int = 0) -> None:
    if depth > 64:
        raise TraceError("INVALID_DATA", "event data nesting exceeds 64 levels")
    if value is None or isinstance(value, (str, bool, int)):
        return
    if isinstance(value, float):
        if not math.isfinite(value):
            raise TraceError("INVALID_DATA", "event data numbers must be finite")
        return
    if isinstance(value, list):
        for item in value:
            _validate_json(item, depth=depth + 1)
        return
    if isinstance(value, dict):
        if any(not isinstance(key, str) for key in value):
            raise TraceError("INVALID_DATA", "event data object keys must be strings")
        for item in value.values():
            _validate_json(item, depth=depth + 1)
        return
    raise TraceError("INVALID_DATA", f"unsupported event data type: {type(value).__name__}")


def _decode_line(raw: bytes, line_number: int, expected_sequence: int | None) -> TraceEvent:
    try:
        value = json.loads(raw.decode("utf-8"), parse_constant=lambda token: (_ for _ in ()).throw(ValueError(token)))
    except (UnicodeDecodeError, json.JSONDecodeError, ValueError) as exc:
        raise TraceError("INVALID_JSON", "trace line is not valid finite UTF-8 JSON",
                         line_number=line_number) from exc
    if not isinstance(value, dict):
        raise TraceError("INVALID_RECORD", "trace record must be an object", line_number=line_number)
    required = {"schema_version", "sequence", "timestamp_ns", "trace_id", "kind", "data"}
    if set(value) != required:
        raise TraceError("INVALID_RECORD", "trace record has missing or extra fields", line_number=line_number)
    if type(value["schema_version"]) is not int or value["schema_version"] != SCHEMA_VERSION:
        raise TraceError("UNSUPPORTED_SCHEMA", f"unsupported schema version {value['schema_version']!r}",
                         line_number=line_number)
    sequence = value["sequence"]
    timestamp = value["timestamp_ns"]
    if type(sequence) is not int or sequence < 1 or (expected_sequence is not None and sequence != expected_sequence):
        raise TraceError("SEQUENCE_MISMATCH", "trace sequence is invalid or not contiguous",
                         line_number=line_number)
    if type(timestamp) is not int or timestamp < 0:
        raise TraceError("INVALID_RECORD", "timestamp_ns must be a non-negative integer",
                         line_number=line_number)
    if not isinstance(value["trace_id"], str) or not value["trace_id"]:
        raise TraceError("INVALID_RECORD", "trace_id must be a non-empty string", line_number=line_number)
    if not isinstance(value["kind"], str) or not value["kind"]:
        raise TraceError("INVALID_RECORD", "kind must be a non-empty string", line_number=line_number)
    if not isinstance(value["data"], dict):
        raise TraceError("INVALID_RECORD", "data must be an object", line_number=line_number)
    _validate_json(value["data"])
    return TraceEvent(sequence, timestamp, value["trace_id"], value["kind"], value["data"])


def read_trace(path: str | os.PathLike[str], *, max_event_bytes: int = DEFAULT_MAX_EVENT_BYTES) -> Iterator[TraceEvent]:
    """Yield validated events in file order; malformed/truncated lines raise."""
    if type(max_event_bytes) is not int or max_event_bytes < 64:
        raise TraceError("INVALID_LIMIT", "max_event_bytes must be an integer of at least 64")
    with Path(path).open("rb") as handle:
        expected = 1
        while True:
            raw = handle.readline(max_event_bytes + 2)
            if not raw:
                return
            if len(raw) > max_event_bytes + 1 or (len(raw) == max_event_bytes + 1 and not raw.endswith(b"\n")):
                raise TraceError("EVENT_TOO_LARGE", "trace event exceeds max_event_bytes",
                                 line_number=expected)
            if not raw.endswith(b"\n"):
                raise TraceError("TRUNCATED_RECORD", "trace record is missing its newline terminator",
                                 line_number=expected)
            event = _decode_line(raw[:-1], expected, expected)
            yield event
            expected += 1


class TraceRecorder:
    """Thread-safe append-only recorder. Use one recorder per trace file."""

    def __init__(
        self,
        path: str | os.PathLike[str],
        *,
        trace_id: str | None = None,
        max_event_bytes: int = DEFAULT_MAX_EVENT_BYTES,
        clock_ns: Callable[[], int] = time.time_ns,
        text_filter: Callable[[str], str] | None = None,
    ) -> None:
        if type(max_event_bytes) is not int or max_event_bytes < 64:
            raise TraceError("INVALID_LIMIT", "max_event_bytes must be an integer of at least 64")
        if not callable(clock_ns):
            raise TraceError("INVALID_CLOCK", "clock_ns must be callable")
        if text_filter is not None and not callable(text_filter):
            raise TraceError("INVALID_FILTER", "text_filter must be callable")
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.trace_id = trace_id or uuid.uuid4().hex
        if not isinstance(self.trace_id, str) or not self.trace_id.strip():
            raise TraceError("INVALID_TRACE_ID", "trace_id must be a non-empty string")
        self.max_event_bytes = max_event_bytes
        self._clock_ns = clock_ns
        self._text_filter = text_filter
        self._lock = threading.RLock()
        self._closed = False
        existing = list(read_trace(self.path, max_event_bytes=max_event_bytes)) if self.path.exists() else []
        self._sequence = existing[-1].sequence if existing else 0

    def _append(self, kind: str, data: Mapping[str, Any], *, trace_id: str | None = None) -> TraceEvent:
        if not isinstance(kind, str) or not kind.strip():
            raise TraceError("INVALID_KIND", "event kind must be a non-empty string")
        if not isinstance(data, Mapping) or any(not isinstance(k, str) for k in data):
            raise TraceError("INVALID_DATA", "event data must be a mapping with string keys")
        payload = dict(data)
        _validate_json(payload)
        with self._lock:
            if self._closed:
                raise TraceError("CLOSED", "trace recorder is closed")
            timestamp = self._clock_ns()
            if type(timestamp) is not int or timestamp < 0:
                raise TraceError("INVALID_CLOCK", "clock_ns must return a non-negative integer")
            event = TraceEvent(self._sequence + 1, timestamp, trace_id or self.trace_id,
                               kind.strip(), payload)
            encoded = (json.dumps(event.as_dict(), ensure_ascii=False, sort_keys=True,
                                  separators=(",", ":"), allow_nan=False) + "\n").encode("utf-8")
            if len(encoded) > self.max_event_bytes:
                raise TraceError("EVENT_TOO_LARGE", "encoded trace event exceeds max_event_bytes")
            try:
                with self.path.open("ab") as handle:
                    handle.write(encoded)
                    handle.flush()
                    os.fsync(handle.fileno())
            except OSError as exc:
                raise TraceError("WRITE_FAILED", str(exc)) from exc
            self._sequence = event.sequence
            return event

    def record(self, kind: str, **data: Any) -> TraceEvent:
        """Append a custom JSON-compatible event."""
        return self._append(kind, data)

    def record_prompt(self, prompt: str, *, role: str = "user", model: str | None = None,
                      trace_id: str | None = None, **metadata: Any) -> TraceEvent:
        if not isinstance(prompt, str) or not isinstance(role, str) or not role.strip():
            raise TraceError("INVALID_PROMPT", "prompt and role must be strings; role cannot be empty")
        text = self._text_filter(prompt) if self._text_filter else prompt
        if not isinstance(text, str):
            raise TraceError("INVALID_FILTER", "text_filter must return a string")
        data: dict[str, Any] = {"role": role.strip(), "prompt": text}
        if model is not None:
            if not isinstance(model, str) or not model.strip():
                raise TraceError("INVALID_MODEL", "model must be a non-empty string when supplied")
            data["model"] = model
        data.update(metadata)
        return self._append("prompt", data, trace_id=trace_id)

    def record_tool_call(self, tool: str, arguments: Mapping[str, Any], *, result: Any = None,
                         error: str | None = None, duration_ms: float | None = None,
                         trace_id: str | None = None) -> TraceEvent:
        if not isinstance(tool, str) or not tool.strip():
            raise TraceError("INVALID_TOOL", "tool name must be non-empty")
        if not isinstance(arguments, Mapping):
            raise TraceError("INVALID_ARGUMENTS", "tool arguments must be a mapping")
        data: dict[str, Any] = {"tool": tool.strip(), "arguments": dict(arguments)}
        if error is not None:
            if not isinstance(error, str):
                raise TraceError("INVALID_ERROR", "tool error must be text")
            data["error"] = error
        else:
            data["result"] = result
        if duration_ms is not None:
            if isinstance(duration_ms, bool) or not isinstance(duration_ms, (int, float)) \
                    or not math.isfinite(duration_ms) or duration_ms < 0:
                raise TraceError("INVALID_DURATION", "duration_ms must be finite and non-negative")
            data["duration_ms"] = float(duration_ms)
        return self._append("tool_call", data, trace_id=trace_id)

    def record_timing(self, operation: str, duration_ms: float, *,
                      trace_id: str | None = None, **attributes: Any) -> TraceEvent:
        if not isinstance(operation, str) or not operation.strip():
            raise TraceError("INVALID_OPERATION", "operation must be non-empty")
        if isinstance(duration_ms, bool) or not isinstance(duration_ms, (int, float)) \
                or not math.isfinite(duration_ms) or duration_ms < 0:
            raise TraceError("INVALID_DURATION", "duration_ms must be finite and non-negative")
        data = {"operation": operation.strip(), "duration_ms": float(duration_ms), **attributes}
        return self._append("timing", data, trace_id=trace_id)

    def events(self) -> Iterator[TraceEvent]:
        return read_trace(self.path, max_event_bytes=self.max_event_bytes)

    def close(self) -> None:
        with self._lock:
            self._closed = True

    def __enter__(self) -> "TraceRecorder":
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()
