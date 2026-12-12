"""Live Server-Sent Events telemetry stream (/api/telemetry/stream)."""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any, Iterator

ROOT = Path(__file__).resolve().parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from atlas.diagnostics import DiagnosticsCollector


def telemetry_stream(
    collector: DiagnosticsCollector | None = None,
    max_events: int | None = None,
    interval_s: float = 1.0,
) -> Iterator[str]:
    """Yield 1Hz Server-Sent Events frames with live diagnostics metrics."""
    diag = collector or DiagnosticsCollector()
    count = 0
    while max_events is None or count < max_events:
        snap: dict[str, Any] = diag.snapshot()
        snap["tick"] = count
        snap["ts"] = round(time.time(), 3)
        yield f"event: telemetry\ndata: {json.dumps(snap)}\n\n"
        count += 1
        if max_events is not None and count >= max_events:
            break
        if interval_s > 0:
            time.sleep(interval_s)


def main() -> int:
    frames = list(telemetry_stream(max_events=3, interval_s=0.0))
    assert len(frames) == 3
    for i, frame in enumerate(frames):
        assert frame.startswith("event: telemetry\ndata: ")
        payload = json.loads(frame.split("data: ", 1)[1].strip())
        assert payload["tick"] == i
    print("TELEMETRY_STREAM_PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
