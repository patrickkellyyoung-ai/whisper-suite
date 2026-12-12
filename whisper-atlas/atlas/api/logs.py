"""Read a bounded tail of a server-configured runtime JSONL file."""
from __future__ import annotations

import json
from pathlib import Path


def recent_logs(path: str | Path, *, subsystem: str = "", limit: int = 200,
                max_bytes: int = 1024 * 1024) -> dict:
    if not 1 <= limit <= 500 or max_bytes <= 0:
        raise ValueError("limit must be 1-500 and max_bytes must be positive")
    with Path(path).open("rb") as stream:
        stream.seek(0, 2)
        size = stream.tell()
        start = max(0, size - max_bytes)
        stream.seek(start)
        data = stream.read(max_bytes)
    if start:
        # The first line may start before our bounded window.
        data = data.partition(b"\n")[2]
    complete = data.rsplit(b"\n", 1)[0] if b"\n" in data else b""
    events = []
    for line in complete.splitlines():
        if not line.strip():
            continue
        event = json.loads(line.decode("utf-8"))
        if not isinstance(event, dict):
            raise ValueError("runtime JSONL records must be objects")
        if not subsystem or event.get("subsystem", event.get("hop")) == subsystem:
            events.append(event)
    return {"events": events[-limit:], "truncated": bool(start or len(events) > limit)}
