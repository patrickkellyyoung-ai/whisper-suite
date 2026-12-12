"""Request-id tracing from HTTP through the scheduler to the backend (ATLAS-249).

Each hop appends one JSON object to a JSONL log. The same ``X-Request-Id``
is present on every line for that call.
"""
from __future__ import annotations

import json
import sys
import uuid
from typing import Optional, Sequence, TextIO

HEADER = "X-Request-Id"
_HOPS = ("http", "scheduler", "backend")


class TraceError(ValueError):
    pass


def request_id_from_headers(headers: dict) -> str:
    if not isinstance(headers, dict):
        raise TraceError("headers must be a dict")
    found = None
    for key, value in headers.items():
        if str(key).lower() == HEADER.lower():
            found = str(value).strip()
            break
    if not found:
        found = uuid.uuid4().hex
    if any(ch.isspace() for ch in found) or len(found) > 80:
        raise TraceError("request id must be a single token")
    return found


class Tracer:
    def __init__(self, log: TextIO) -> None:
        self._log = log

    def emit(self, request_id: str, hop: str, event: str, **fields: object) -> dict:
        if hop not in _HOPS:
            raise TraceError(f"unknown hop {hop}")
        if not request_id or not event:
            raise TraceError("request_id and event are required")
        row = {"request_id": request_id, "hop": hop, "event": event, **fields}
        self._log.write(json.dumps(row, sort_keys=True) + "\n")
        self._log.flush()
        return row

    def follow(self, headers: dict, *, prompt_tokens: int) -> str:
        """Record the three hops and return the response header value."""
        if prompt_tokens < 0:
            raise TraceError("prompt_tokens must be >= 0")
        rid = request_id_from_headers(headers)
        self.emit(rid, "http", "accepted", header=HEADER)
        self.emit(rid, "scheduler", "queued", prompt_tokens=prompt_tokens)
        self.emit(rid, "backend", "decode_started", prompt_tokens=prompt_tokens)
        return rid


def read_jsonl(text: str) -> list[dict]:
    rows = []
    for line in text.splitlines():
        if line.strip():
            rows.append(json.loads(line))
    return rows


def _self_test() -> None:
    import io
    buf = io.StringIO()
    tracer = Tracer(buf)
    rid = tracer.follow({HEADER: "req-chat-7"}, prompt_tokens=12)
    assert rid == "req-chat-7"
    rows = read_jsonl(buf.getvalue())
    assert [row["hop"] for row in rows] == ["http", "scheduler", "backend"]
    assert {row["request_id"] for row in rows} == {"req-chat-7"}
    assert all("request_id" in row and "event" in row for row in rows)
    # A missing header still produces one id shared by every hop.
    buf2 = io.StringIO()
    generated = Tracer(buf2).follow({}, prompt_tokens=0)
    rows2 = read_jsonl(buf2.getvalue())
    assert len(generated) >= 8
    assert len({row["request_id"] for row in rows2}) == 1
    try:
        request_id_from_headers({HEADER: "bad id"})
        raise AssertionError("whitespace id must fail")
    except TraceError:
        pass
    try:
        Tracer(io.StringIO()).emit("abc", "disk", "write")
        raise AssertionError("unknown hop must fail")
    except TraceError:
        pass
    print("ATLAS_249_OK")


def main(argv: Optional[Sequence[str]] = None) -> int:
    if argv is None and len(sys.argv) == 1:
        _self_test()
        return 0
    raise SystemExit("tracing.py runs its self-test with no arguments")


if __name__ == "__main__":
    raise SystemExit(main())
