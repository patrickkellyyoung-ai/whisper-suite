"""WHISP-152 acceptance tests: runtime numerical/string/collection benchmarks."""

import json

import pytest

from benchmarks.whisp_runtime_bench import (
    build_report,
    builtin_workloads,
    percentile,
    render_markdown,
    run_benchmark,
)


def test_percentile_known_values():
    values = [1.0, 2.0, 3.0, 4.0, 5.0]
    assert percentile(values, 0) == 1.0
    assert percentile(values, 50) == 3.0
    assert percentile(values, 95) == pytest.approx(4.8)
    assert percentile(values, 100) == 5.0
    with pytest.raises(ValueError):
        percentile([], 50)
    with pytest.raises(ValueError):
        percentile(values, -1)


def test_fake_clock_benchmark_is_exact():
    ticks = iter(range(0, 10_000_000_000, 1_000_000))  # 1ms steps (ns)
    result = run_benchmark(
        "fake", "numerical", lambda: "same", reps=5, warmup=1,
        time_fn=lambda: next(ticks),
    )
    assert result.median_ms == pytest.approx(1.0)
    assert result.ops_per_sec == pytest.approx(1000.0)
    assert result.min_ms <= result.median_ms <= result.max_ms


def test_non_reproducible_workload_rejected():
    counter = [0]

    def flaky():
        counter[0] += 1
        return counter[0]

    with pytest.raises(ValueError, match="not reproducible"):
        run_benchmark("flaky", "string", flaky, reps=3, warmup=0)


def test_workload_names_and_categories():
    workloads = builtin_workloads()
    assert [name for name, _, _ in workloads] == [
        "lexer_tokenize_200_lines",
        "interpreter_run_source",
        "host_numeric_loop_2000",
        "strings_graphemes",
        "strings_regex_findall",
        "strings_split_join",
        "marshal_nested_roundtrip",
    ]
    assert {category for _, category, _ in workloads} == {"frontend", "numerical", "string", "collection"}


def test_workloads_are_reproducible_and_correct():
    by_name = {name: fn for name, _, fn in builtin_workloads()}
    assert by_name["interpreter_run_source"]() == 15
    assert by_name["marshal_nested_roundtrip"]() is True
    assert by_name["host_numeric_loop_2000"]() == sum(i * i - i for i in range(2000))
    for name, fn in by_name.items():
        assert fn() == fn(), f"{name} must be reproducible"


def test_report_shape_sorted_and_json_ready():
    results = [run_benchmark(name, category, fn, reps=3, warmup=1) for name, category, fn in builtin_workloads()]
    report = build_report(results)
    assert report["schema"] == "whisp-runtime-bench/v1"
    assert report["categories"] == ["collection", "frontend", "numerical", "string"]
    payload = json.dumps(report)
    assert "lexer_tokenize_200_lines" in payload
    markdown = render_markdown(report)
    assert "| Category | Benchmark |" in markdown
    for row in report["results"]:
        assert row["checksum"]
        assert row["reps"] == 3
        assert row["min_ms"] <= row["median_ms"] <= row["max_ms"]


def test_benchmark_input_validation():
    with pytest.raises(ValueError):
        run_benchmark("x", "numerical", lambda: 1, reps=0)
    with pytest.raises(ValueError):
        run_benchmark("x", "numerical", lambda: 1, reps=1, warmup=-1)
