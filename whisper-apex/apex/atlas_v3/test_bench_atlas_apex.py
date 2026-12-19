"""Tests for the ATLAS v3 end-to-end latency benchmark (APEX2-089)."""

import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import bench_atlas_apex as b  # noqa: E402


class Ticks:
    """Deterministic clock: each call advances by the next value in ``steps``."""

    def __init__(self, *steps):
        self._t = 0.0
        self._steps = list(steps)

    def __call__(self):
        if self._steps:
            self._t += self._steps.pop(0)
        return self._t


def stream(*chunks, delay=0.0):
    def send(prompt):
        for c in chunks:
            yield c
    return send


def test_percentile_nearest_rank():
    assert b.percentile([1, 2, 3, 4], 50) == 2
    assert b.percentile([1, 2, 3, 4], 95) == 4


def test_percentile_empty_is_zero():
    assert b.percentile([], 95) == 0.0


def test_percentile_bad_range():
    with pytest.raises(ValueError):
        b.percentile([1], 0)


def test_run_records_ttft_at_first_nonempty_chunk():
    # start=0; first chunk seen at t=0.3; end at t=1.0
    clock = Ticks(0.0, 0.3, 0.2, 0.2)
    r = b.run_once(stream("", "hi", " there"), "p", clock=clock)
    assert r.ok
    assert r.ttft_s == pytest.approx(0.3)
    assert r.tokens == 2


def test_empty_chunks_are_not_tokens():
    r = b.run_once(stream("", "", "a"), "p", clock=Ticks(0.0, 0.1, 0.1))
    assert r.tokens == 1


def test_run_with_no_output_has_no_ttft():
    r = b.run_once(stream(), "p", clock=Ticks(0.0, 0.5))
    assert r.ok
    assert r.ttft_s is None
    assert r.tokens == 0
    assert r.tokens_per_s is None


def test_failed_run_is_counted_with_error_text():
    def boom(prompt):
        yield "partial"
        raise TimeoutError("upstream stalled")
    r = b.run_once(boom, "p", clock=Ticks(0.0, 0.1, 0.2))
    assert r.ok is False
    assert "upstream stalled" in r.error
    assert r.tokens == 1


def test_tokens_per_s_uses_generation_span():
    # ttft 1.0s, total 3.0s, 4 tokens -> 4 / 2.0 = 2.0 tok/s
    r = b.RunResult(True, 1.0, 3.0, 4)
    assert r.tokens_per_s == pytest.approx(2.0)


def test_tokens_per_s_none_when_span_not_positive():
    r = b.RunResult(True, 2.0, 2.0, 3)
    assert r.tokens_per_s is None


def test_benchmark_requires_prompts():
    with pytest.raises(ValueError):
        b.benchmark(stream("a"), [])


def test_benchmark_counts_runs_and_failures():
    def flaky(prompt):
        if prompt == "bad":
            raise ConnectionError("down")
        yield "ok"

    report = b.benchmark(flaky, ["good", "bad", "good"], clock=Ticks(*([0.0, 0.1, 0.2] * 3)))
    assert report.runs == 3
    assert report.failures == 1


def test_benchmark_without_slo_has_no_violations():
    report = b.benchmark(stream("a", "b"), ["x"], clock=Ticks(0.0, 0.1, 0.2))
    assert report.violations == ()
    assert report.passed


def test_slo_passes_when_within_budget():
    slo = b.Slo(max_p95_ttft_s=1.0, max_p95_total_s=5.0, min_mean_tokens_per_s=0.1)
    report = b.benchmark(stream("a", "b"), ["x"], slo=slo, clock=Ticks(0.0, 0.1, 0.5))
    assert report.passed


def test_slo_flags_slow_ttft():
    slo = b.Slo(max_p95_ttft_s=0.1, max_p95_total_s=10.0, min_mean_tokens_per_s=0.0)
    report = b.benchmark(stream("a"), ["x"], slo=slo, clock=Ticks(0.0, 0.5, 0.1))
    assert not report.passed
    assert any("TTFT" in v for v in report.violations)


def test_slo_flags_slow_total():
    slo = b.Slo(max_p95_ttft_s=10.0, max_p95_total_s=0.2, min_mean_tokens_per_s=0.0)
    report = b.benchmark(stream("a"), ["x"], slo=slo, clock=Ticks(0.0, 0.05, 0.5))
    assert any("total" in v for v in report.violations)


def test_slo_flags_low_throughput():
    slo = b.Slo(max_p95_ttft_s=10.0, max_p95_total_s=10.0, min_mean_tokens_per_s=100.0)
    report = b.benchmark(stream("a", "b"), ["x"], slo=slo, clock=Ticks(0.0, 0.1, 1.1))
    assert any("tok/s" in v for v in report.violations)


def test_slo_flags_failure_rate():
    def always_fail(prompt):
        raise RuntimeError("no")
        yield  # pragma: no cover
    slo = b.Slo(max_p95_ttft_s=10.0, max_p95_total_s=10.0, min_mean_tokens_per_s=0.0)
    report = b.benchmark(always_fail, ["x"], slo=slo, clock=Ticks(0.0, 0.1))
    assert not report.passed
    assert any("failure rate" in v for v in report.violations)


def test_failure_budget_allows_some_failures():
    def sometimes(prompt):
        if prompt == "bad":
            raise RuntimeError("x")
        yield "ok"
    slo = b.Slo(max_p95_ttft_s=10.0, max_p95_total_s=10.0,
                min_mean_tokens_per_s=0.0, max_failure_rate=0.5)
    report = b.benchmark(sometimes, ["bad", "good"], slo=slo,
                         clock=Ticks(*([0.0, 0.1, 0.2, 0.3] * 2)))
    assert not any("failure rate" in v for v in report.violations)


def test_format_report_shows_status_and_violations():
    report = b.BenchReport(runs=2, failures=0, p50_ttft_s=0.1, p95_ttft_s=0.2,
                           p50_total_s=1.0, p95_total_s=2.0, mean_tokens_per_s=5.0,
                           violations=("p95 TTFT too high",))
    text = b.format_report(report)
    assert text.startswith("FAIL")
    assert "violation: p95 TTFT too high" in text


def test_format_report_pass():
    report = b.BenchReport(runs=1, failures=0, p50_ttft_s=0.1, p95_ttft_s=0.1,
                           p50_total_s=0.2, p95_total_s=0.2, mean_tokens_per_s=9.0)
    assert b.format_report(report).startswith("PASS")


def test_main_runs_standin_and_passes():
    assert b.main([]) == 0


if __name__ == "__main__":
    import pytest as _pytest

    code = _pytest.main([__file__, "-p", "no:cacheprovider", "-v", *sys.argv[1:]])
    if code == 0:
        print("APEX2-089-R2 PASS")
    raise SystemExit(code)
