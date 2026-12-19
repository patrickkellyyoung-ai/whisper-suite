"""Native ATLAS telemetry adapter for Console Pro (ATLAS3-175).

This module reports the in-process pure-silicon selector and engine state in a
JSON-safe shape that Console Pro can merge into its existing status response.
It never starts a child process or an inference server.
"""
from __future__ import annotations

import json
import sys
import time
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

TOKEN = "ATLAS3-175_OK"


@dataclass(frozen=True)
class BackendTelemetry:
    name: str
    available: bool
    verified: bool
    score: float
    probe_ms: float | None
    detail: str


def _json_number(value: Any) -> float | None:
    if value is None:
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if number == number and abs(number) != float("inf") else None


class NativeConsoleTelemetry:
    """Collect selector evidence and format it for Console Pro status polling."""

    def __init__(self, selector: Any = None, clock=time.perf_counter):
        if selector is None:
            from atlas.native.cutover.silicon_selector import SiliconDeviceSelector
            selector = SiliconDeviceSelector(verify=True)
        self.selector = selector
        self.clock = clock
        self._last: dict[str, Any] | None = None

    def snapshot(self, preferred: str | None = None) -> dict[str, Any]:
        started = self.clock()
        selection = self.selector.select(preferred=preferred, verify=True)
        engine = selection.engine
        info = engine.info()
        scores = [BackendTelemetry(
            name=str(score.backend), available=bool(score.available),
            verified=bool(score.verified), score=_json_number(score.score) or 0.0,
            probe_ms=_json_number(score.probe_ms), detail=str(score.detail),
        ) for score in selection.scores]
        elapsed = max(0.0, (self.clock() - started) * 1000.0)
        selected_info = next((item for item in info.get("backends", [])
                              if item.get("name") == selection.backend), {})
        report = {
            "ok": True,
            "source": "atlas-pure-silicon",
            "selected": str(selection.backend),
            "requested": selection.requested,
            "device_index": int(info.get("device_index", 0)),
            "selected_detail": str(selected_info.get("detail", "")),
            "verified": bool(next((s.verified for s in selection.scores
                                    if s.backend == selection.backend), False)),
            "probe_ms": round(elapsed, 3),
            "observed_at": datetime.now(timezone.utc).isoformat(timespec="milliseconds"),
            "backends": [asdict(item) for item in scores],
            "evidence": [str(value) for value in selection.evidence],
        }
        self._last = report
        return report

    def merge_status(self, console_status: dict[str, Any], preferred: str | None = None) -> dict[str, Any]:
        if not isinstance(console_status, dict):
            raise TypeError("console_status must be a dictionary")
        merged = dict(console_status)
        merged["native_atlas"] = self.snapshot(preferred=preferred)
        return merged

    def cached_snapshot(self) -> dict[str, Any] | None:
        return None if self._last is None else json.loads(json.dumps(self._last))


def collect_native_telemetry(preferred: str | None = None, selector: Any = None) -> dict[str, Any]:
    return NativeConsoleTelemetry(selector=selector).snapshot(preferred=preferred)


def main() -> int:
    report = collect_native_telemetry()
    print(json.dumps(report, indent=2, sort_keys=True))
    print(TOKEN)
    return 0 if report.get("ok") and report.get("selected") else 1


if __name__ == "__main__":
    raise SystemExit(main())
