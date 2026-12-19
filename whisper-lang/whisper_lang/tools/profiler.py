"""Flamegraph / timing profiler for Whisper Lang (WHISP-626).

Provides hierarchical nanosecond timing spans, aggregated per-function
timing summaries, and folded-stack flamegraph export.
"""

from __future__ import annotations

import time
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any, Dict, Iterator, List


@dataclass(frozen=True)
class ProfileSpan:
    """Single recorded execution span."""

    stack: str
    name: str
    duration_ns: int
    depth: int

    @property
    def duration_ms(self) -> float:
        return self.duration_ns / 1_000_000.0


class WhisperProfiler:
    """Hierarchical timing profiler with folded-stack flamegraph export."""

    def __init__(self) -> None:
        self._stack: List[str] = []
        self.spans: List[ProfileSpan] = []

    @contextmanager
    def span(self, name: str) -> Iterator[None]:
        self._stack.append(name)
        stack_key = ";".join(self._stack)
        depth = len(self._stack) - 1
        t0 = time.perf_counter_ns()
        try:
            yield
        finally:
            dt = max(1, time.perf_counter_ns() - t0)
            self.spans.append(ProfileSpan(stack=stack_key, name=name, duration_ns=dt, depth=depth))
            self._stack.pop()

    def summary(self) -> List[Dict[str, Any]]:
        agg: Dict[str, Dict[str, Any]] = {}
        for sp in self.spans:
            entry = agg.setdefault(sp.name, {"name": sp.name, "calls": 0, "total_ns": 0})
            entry["calls"] += 1
            entry["total_ns"] += sp.duration_ns
        out = [
            {
                "name": v["name"],
                "calls": v["calls"],
                "total_ms": round(v["total_ns"] / 1_000_000.0, 4),
            }
            for v in agg.values()
        ]
        out.sort(key=lambda r: r["total_ms"], reverse=True)
        return out

    def to_folded_stacks(self) -> str:
        """Export recorded spans in folded-stack flamegraph format."""
        totals: Dict[str, int] = {}
        for sp in self.spans:
            totals[sp.stack] = totals.get(sp.stack, 0) + max(1, sp.duration_ns // 1_000)
        return "\n".join(f"{stack} {us}" for stack, us in sorted(totals.items()))


def main() -> int:
    prof = WhisperProfiler()
    with prof.span("main"):
        with prof.span("lex"):
            time.sleep(0.005)
        with prof.span("parse"):
            for _ in range(3):
                with prof.span("parse_expr"):
                    time.sleep(0.002)

    folded = prof.to_folded_stacks()
    assert "main;lex " in folded
    assert "main;parse;parse_expr " in folded

    summary = prof.summary()
    names = {row["name"]: row for row in summary}
    assert names["parse_expr"]["calls"] == 3
    assert names["main"]["total_ms"] > 0.0

    print("WHISP-626_PROFILER_PASS: timing summary and folded-stack flamegraph verified")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
