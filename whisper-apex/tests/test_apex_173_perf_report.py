"""APEX-173 acceptance tests: reproducible performance & latency report."""

import json

import pytest

from benchmarks.apex_perf_report import (
    BenchResult,
    _builtin_workloads,
    build_report,
    percentile,
    render_markdown,
    run_benchmark,
)


def test_percentile_known_values():
    values = [1.0, 2.0, 3.0, 4.0, 5.0]
    assert percentile(values, 0) == 1.0
    assert percentile(values, 50) == 3.0
    assert percentile(values, 100) == 5.0
    assert percentile(values, 95) == pytest.approx(4.8)
    assert percentile([7.0], 95) == 7.0
    with pytest.raises(ValueError):
        percentile([], 50)
    with pytest.raises(ValueError):
        percentile(values, 101)


def test_run_benchmark_with_fake_clock_is_deterministic():
    ticks = iter(range(0, 10_000_000_000, 1_000_000))  # 1ms steps in ns
    result = run_benchmark(
        "fake", lambda: "same-work", reps=5, warmup=1,
        time_fn=lambda: next(ticks),
    )
    assert result.reps == 5
    assert result.median_ms == pytest.approx(1.0)
    assert result.min_ms == pytest.approx(1.0)
    assert result.ops_per_sec == pytest.approx(1000.0)


def test_run_benchmark_rejects_non_reproducible_work():
    counter = [0]

    def flaky():
        counter[0] += 1
        return counter[0]

    with pytest.raises(ValueError, match="not reproducible"):
        # reps=3 with default clock: checksums differ across reps.
        run_benchmark("flaky", flaky, reps=3, warmup=0)


def test_run_benchmark_validates_inputs():
    with pytest.raises(ValueError):
        run_benchmark("x", lambda: 1, reps=0)
    with pytest.raises(ValueError):
        run_benchmark("x", lambda: 1, reps=1, warmup=-1)


def test_builtin_workloads_run_and_are_reproducible(tmp_path):
    workloads = _builtin_workloads(tmp_path)
    names = [name for name, _ in workloads]
    assert names == [
        "ingest_small_tree",
        "secret_set_get_redact",
        "conflict_detect_batch",
        "takeover_cycle",
        "seeded_hash_loop",
    ]
    for name, fn in workloads:
        first = fn()
        second = fn()
        assert first == second, f"{name} workload must be reproducible"


def test_report_shape_and_markdown(tmp_path):
    results = [run_benchmark(name, fn, reps=3, warmup=1) for name, fn in _builtin_workloads(tmp_path)]
    report = build_report(results)
    assert report["schema"] == "apex-perf-report/v1"
    assert len(report["results"]) == 5
    assert report["fastest"] and report["slowest"]
    medians = [row["median_ms"] for row in report["results"]]
    assert medians == sorted(medians), "results are sorted by median latency"
    for row in report["results"]:
        assert row["reps"] == 3
        assert row["checksum"]
        assert row["min_ms"] <= row["median_ms"] <= row["max_ms"]
        assert row["p95_ms"] >= row["median_ms"] or row["reps"] == 1
    markdown = render_markdown(report)
    assert "| Benchmark |" in markdown
    assert all(row["name"] in markdown for row in report["results"])
    json.dumps(report)  # must be JSON-serialisable end to end


def test_environment_record_fields():
    from benchmarks.apex_perf_report import environment_record

    env = environment_record()
    assert env["python"] and env["machine"] and env["cpu_count"] >= 1
    assert env["generated_at"].endswith("Z")
