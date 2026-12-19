"""Concurrent multi-server MCP fan-out benchmark (APEX2-059).

Sends the same request to several MCP servers at once, each in its own worker
thread, and measures per-server latency, success, timeout and error. Results
are summarised as p50/p95/mean latency plus success counts, so the APEX tool
bridge can see how a fan-out behaves before it trusts one.

Each target is any callable ``fn(payload) -> Any``. A real MCP client is passed
in by the caller; this module only schedules, times and aggregates.
"""

from __future__ import annotations

import concurrent.futures as cf
import math
import statistics
import sys
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Mapping, Sequence


@dataclass(frozen=True)
class Target:
    name: str
    call: Callable[[Any], Any]


@dataclass(frozen=True)
class CallResult:
    server: str
    ok: bool
    latency_s: float
    error: str | None = None
    timed_out: bool = False


@dataclass(frozen=True)
class FanoutSummary:
    total: int
    succeeded: int
    failed: int
    timed_out: int
    p50_s: float
    p95_s: float
    mean_s: float
    wall_s: float
    results: tuple[CallResult, ...] = field(default_factory=tuple)


def percentile(samples: Sequence[float], pct: float) -> float:
    """Nearest-rank percentile. ``pct`` is in (0, 100]. Empty input returns 0.0."""
    if not 0 < pct <= 100:
        raise ValueError("pct must be within (0, 100]")
    if not samples:
        return 0.0
    ordered = sorted(samples)
    rank = math.ceil(pct / 100.0 * len(ordered))
    return ordered[max(rank, 1) - 1]


def _timed_call(target: Target, payload: Any) -> CallResult:
    start = time.perf_counter()
    try:
        target.call(payload)
    except Exception as exc:  # noqa: BLE001 - every server failure is data here
        return CallResult(
            server=target.name,
            ok=False,
            latency_s=time.perf_counter() - start,
            error=f"{type(exc).__name__}: {exc}",
        )
    return CallResult(server=target.name, ok=True, latency_s=time.perf_counter() - start)


def fan_out(
    targets: Sequence[Target],
    payload: Any,
    timeout_s: float = 10.0,
    max_workers: int | None = None,
) -> FanoutSummary:
    """Run ``payload`` against every target concurrently and summarise.

    A target that does not finish within ``timeout_s`` is recorded as timed out.
    Its worker keeps running in the background, but the benchmark does not wait
    for it. Latency samples cover only the calls that completed.
    """
    if timeout_s <= 0:
        raise ValueError("timeout_s must be positive")
    names = [t.name for t in targets]
    if len(set(names)) != len(names):
        raise ValueError("target names must be unique")
    if not targets:
        return FanoutSummary(0, 0, 0, 0, 0.0, 0.0, 0.0, 0.0, ())

    workers = max_workers or len(targets)
    pool = cf.ThreadPoolExecutor(max_workers=workers)
    wall_start = time.perf_counter()
    futures = {pool.submit(_timed_call, t, payload): t for t in targets}
    results: list[CallResult] = []
    done, not_done = cf.wait(futures, timeout=timeout_s)
    for fut in done:
        results.append(fut.result())
    for fut in not_done:
        results.append(CallResult(server=futures[fut].name, ok=False,
                                  latency_s=timeout_s, error="timeout", timed_out=True))
    pool.shutdown(wait=False, cancel_futures=True)
    wall = time.perf_counter() - wall_start

    results.sort(key=lambda r: r.server)
    completed = [r.latency_s for r in results if r.ok]
    succeeded = sum(1 for r in results if r.ok)
    timed_out = sum(1 for r in results if r.timed_out)
    return FanoutSummary(
        total=len(results),
        succeeded=succeeded,
        failed=len(results) - succeeded,
        timed_out=timed_out,
        p50_s=percentile(completed, 50) if completed else 0.0,
        p95_s=percentile(completed, 95) if completed else 0.0,
        mean_s=statistics.fmean(completed) if completed else 0.0,
        wall_s=wall,
        results=tuple(results),
    )


def format_summary(summary: FanoutSummary) -> str:
    """Human-readable one-block report."""
    return (
        f"servers={summary.total} ok={summary.succeeded} failed={summary.failed} "
        f"timeouts={summary.timed_out} p50={summary.p50_s * 1000:.1f}ms "
        f"p95={summary.p95_s * 1000:.1f}ms mean={summary.mean_s * 1000:.1f}ms "
        f"wall={summary.wall_s * 1000:.1f}ms"
    )


def main(argv: Sequence[str] | None = None) -> int:
    """Benchmark three in-process stand-in servers with different latencies."""
    def make(delay: float) -> Callable[[Any], Any]:
        def call(payload: Any) -> Any:
            time.sleep(delay)
            return {"echo": payload}
        return call

    def broken(payload: Any) -> Any:
        raise ConnectionError("refused")

    targets = [
        Target("fast", make(0.01)),
        Target("medium", make(0.05)),
        Target("broken", broken),
    ]
    summary = fan_out(targets, {"method": "tools/list"}, timeout_s=2.0)
    print(format_summary(summary))
    return 0 if summary.failed == 1 and summary.succeeded == 2 else 1


if __name__ == "__main__":
    sys.exit(main())
