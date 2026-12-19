"""End-to-end latency benchmark for ATLAS v3 behind APEX Studio (APEX2-089).

Each run drives one streamed request through a caller-supplied ``send``
callable. ``send(prompt)`` returns an iterable of text chunks. The benchmark
times the request from start to finish and records:

* TTFT   - time until the first non-empty chunk arrives
* total  - time until the stream is exhausted
* tok/s  - generated tokens (chunks counted as tokens) over the generation span

Runs are aggregated into p50/p95 and checked against an SLO budget. A run that
raises is counted as a failure with its error text, never dropped silently.
"""

from __future__ import annotations

import math
import statistics
import sys
import time
from dataclasses import dataclass, field
from typing import Callable, Iterable, Sequence

Send = Callable[[str], Iterable[str]]


@dataclass(frozen=True)
class RunResult:
    ok: bool
    ttft_s: float | None
    total_s: float
    tokens: int
    error: str | None = None

    @property
    def tokens_per_s(self) -> float | None:
        gen = self.total_s - (self.ttft_s or 0.0)
        if not self.ok or self.tokens == 0 or gen <= 0:
            return None
        return self.tokens / gen


@dataclass(frozen=True)
class Slo:
    max_p95_ttft_s: float
    max_p95_total_s: float
    min_mean_tokens_per_s: float
    max_failure_rate: float = 0.0


@dataclass(frozen=True)
class BenchReport:
    runs: int
    failures: int
    p50_ttft_s: float
    p95_ttft_s: float
    p50_total_s: float
    p95_total_s: float
    mean_tokens_per_s: float
    violations: tuple[str, ...] = field(default_factory=tuple)

    @property
    def passed(self) -> bool:
        return not self.violations


def percentile(samples: Sequence[float], pct: float) -> float:
    """Nearest-rank percentile. Empty input returns 0.0."""
    if not 0 < pct <= 100:
        raise ValueError("pct must be within (0, 100]")
    if not samples:
        return 0.0
    ordered = sorted(samples)
    rank = math.ceil(pct / 100.0 * len(ordered))
    return ordered[max(rank, 1) - 1]


def run_once(send: Send, prompt: str, clock: Callable[[], float] = time.perf_counter) -> RunResult:
    start = clock()
    ttft = None
    tokens = 0
    try:
        for chunk in send(prompt):
            if not chunk:
                continue
            if ttft is None:
                ttft = clock() - start
            tokens += 1
    except Exception as exc:  # noqa: BLE001 - failures are data for the report
        return RunResult(False, ttft, clock() - start, tokens, f"{type(exc).__name__}: {exc}")
    return RunResult(True, ttft, clock() - start, tokens)


def benchmark(send: Send, prompts: Sequence[str], slo: Slo | None = None,
              clock: Callable[[], float] = time.perf_counter) -> BenchReport:
    """Run every prompt once and summarise against ``slo``."""
    if not prompts:
        raise ValueError("at least one prompt is required")
    results = [run_once(send, p, clock) for p in prompts]
    ok = [r for r in results if r.ok]
    failures = len(results) - len(ok)
    ttfts = [r.ttft_s for r in ok if r.ttft_s is not None]
    totals = [r.total_s for r in ok]
    rates = [r.tokens_per_s for r in ok if r.tokens_per_s is not None]
    report = BenchReport(
        runs=len(results),
        failures=failures,
        p50_ttft_s=percentile(ttfts, 50),
        p95_ttft_s=percentile(ttfts, 95),
        p50_total_s=percentile(totals, 50),
        p95_total_s=percentile(totals, 95),
        mean_tokens_per_s=statistics.fmean(rates) if rates else 0.0,
    )
    return _apply_slo(report, slo) if slo is not None else report


def _apply_slo(report: BenchReport, slo: Slo) -> BenchReport:
    violations = []
    if report.runs and report.failures / report.runs > slo.max_failure_rate:
        violations.append(f"failure rate {report.failures}/{report.runs} above budget")
    if report.p95_ttft_s > slo.max_p95_ttft_s:
        violations.append(f"p95 TTFT {report.p95_ttft_s:.3f}s above {slo.max_p95_ttft_s}s")
    if report.p95_total_s > slo.max_p95_total_s:
        violations.append(f"p95 total {report.p95_total_s:.3f}s above {slo.max_p95_total_s}s")
    if report.mean_tokens_per_s < slo.min_mean_tokens_per_s:
        violations.append(
            f"mean {report.mean_tokens_per_s:.2f} tok/s below {slo.min_mean_tokens_per_s}")
    return BenchReport(
        runs=report.runs, failures=report.failures,
        p50_ttft_s=report.p50_ttft_s, p95_ttft_s=report.p95_ttft_s,
        p50_total_s=report.p50_total_s, p95_total_s=report.p95_total_s,
        mean_tokens_per_s=report.mean_tokens_per_s, violations=tuple(violations),
    )


def format_report(report: BenchReport) -> str:
    status = "PASS" if report.passed else "FAIL"
    lines = [
        f"{status} runs={report.runs} failures={report.failures}",
        f"TTFT p50={report.p50_ttft_s * 1000:.1f}ms p95={report.p95_ttft_s * 1000:.1f}ms",
        f"total p50={report.p50_total_s * 1000:.1f}ms p95={report.p95_total_s * 1000:.1f}ms",
        f"tokens/s mean={report.mean_tokens_per_s:.2f}",
    ]
    lines += [f"violation: {v}" for v in report.violations]
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    """Benchmark a stand-in stream so the script runs without a server."""
    def fake_send(prompt: str) -> Iterable[str]:
        time.sleep(0.005)
        for word in prompt.split():
            time.sleep(0.001)
            yield word + " "

    slo = Slo(max_p95_ttft_s=1.0, max_p95_total_s=5.0, min_mean_tokens_per_s=1.0)
    report = benchmark(fake_send, ["hello there world"] * 5, slo=slo)
    print(format_report(report))
    return 0 if report.passed else 1


if __name__ == "__main__":
    sys.exit(main())
