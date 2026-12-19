"""Tests for the MCP fan-out benchmark (APEX2-059)."""

import os
import sys
import threading
import time

import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import bench_mcp_fanout as bf  # noqa: E402


def _echo(delay=0.0):
    def call(payload):
        if delay:
            time.sleep(delay)
        return {"echo": payload}
    return call


def _boom(payload):
    raise ConnectionError("refused")


def test_percentile_nearest_rank():
    samples = [1.0, 2.0, 3.0, 4.0]
    assert bf.percentile(samples, 50) == 2.0
    assert bf.percentile(samples, 95) == 4.0
    assert bf.percentile(samples, 100) == 4.0


def test_percentile_single_sample():
    assert bf.percentile([7.5], 95) == 7.5


def test_percentile_empty_is_zero():
    assert bf.percentile([], 50) == 0.0


def test_percentile_rejects_out_of_range():
    with pytest.raises(ValueError):
        bf.percentile([1.0], 0)
    with pytest.raises(ValueError):
        bf.percentile([1.0], 101)


def test_all_servers_succeed():
    targets = [bf.Target("a", _echo()), bf.Target("b", _echo())]
    s = bf.fan_out(targets, {"q": 1}, timeout_s=5.0)
    assert s.total == 2
    assert s.succeeded == 2
    assert s.failed == 0
    assert s.timed_out == 0


def test_results_are_sorted_by_server_name():
    targets = [bf.Target("zeta", _echo()), bf.Target("alpha", _echo())]
    s = bf.fan_out(targets, None, timeout_s=5.0)
    assert [r.server for r in s.results] == ["alpha", "zeta"]


def test_error_is_recorded_not_raised():
    targets = [bf.Target("good", _echo()), bf.Target("bad", _boom)]
    s = bf.fan_out(targets, None, timeout_s=5.0)
    bad = next(r for r in s.results if r.server == "bad")
    assert bad.ok is False
    assert bad.timed_out is False
    assert "ConnectionError" in bad.error
    assert s.failed == 1


def test_slow_server_times_out_without_blocking():
    gate = threading.Event()

    def hang(payload):
        gate.wait(5.0)

    targets = [bf.Target("fast", _echo()), bf.Target("hang", hang)]
    start = time.perf_counter()
    s = bf.fan_out(targets, None, timeout_s=0.2)
    elapsed = time.perf_counter() - start
    gate.set()
    hung = next(r for r in s.results if r.server == "hang")
    assert hung.timed_out is True
    assert hung.error == "timeout"
    assert s.timed_out == 1
    assert elapsed < 2.0


def test_concurrency_runs_targets_in_parallel():
    targets = [bf.Target(f"s{i}", _echo(0.2)) for i in range(4)]
    s = bf.fan_out(targets, None, timeout_s=5.0)
    # Four 0.2 s calls run serially would take >= 0.8 s.
    assert s.wall_s < 0.7
    assert s.succeeded == 4


def test_max_workers_limits_parallelism():
    targets = [bf.Target(f"s{i}", _echo(0.1)) for i in range(4)]
    s = bf.fan_out(targets, None, timeout_s=5.0, max_workers=1)
    # One worker means four 0.1 s calls run in sequence.
    assert s.wall_s >= 0.35
    assert s.succeeded == 4


def test_payload_is_delivered_to_each_target():
    seen = []

    def record(payload):
        seen.append(payload)

    targets = [bf.Target("a", record), bf.Target("b", record)]
    bf.fan_out(targets, {"method": "tools/list"}, timeout_s=5.0)
    assert seen == [{"method": "tools/list"}, {"method": "tools/list"}]


def test_latency_is_non_negative_and_ordered():
    targets = [bf.Target("a", _echo(0.05)), bf.Target("b", _echo(0.01))]
    s = bf.fan_out(targets, None, timeout_s=5.0)
    assert all(r.latency_s >= 0 for r in s.results)
    assert s.p50_s <= s.p95_s
    assert s.mean_s > 0


def test_summary_counts_add_up():
    targets = [bf.Target("ok", _echo()), bf.Target("bad", _boom)]
    s = bf.fan_out(targets, None, timeout_s=5.0)
    assert s.succeeded + s.failed == s.total


def test_empty_target_list_yields_empty_summary():
    s = bf.fan_out([], None)
    assert s.total == 0
    assert s.p50_s == 0.0


def test_duplicate_names_rejected():
    with pytest.raises(ValueError):
        bf.fan_out([bf.Target("x", _echo()), bf.Target("x", _echo())], None)


def test_non_positive_timeout_rejected():
    with pytest.raises(ValueError):
        bf.fan_out([bf.Target("x", _echo())], None, timeout_s=0)


def test_format_summary_mentions_counts():
    s = bf.fan_out([bf.Target("ok", _echo()), bf.Target("bad", _boom)], None, timeout_s=5.0)
    text = bf.format_summary(s)
    assert "servers=2" in text
    assert "ok=1" in text
    assert "failed=1" in text


def test_main_runs_benchmark_and_returns_zero():
    assert bf.main([]) == 0


if __name__ == "__main__":
    import pytest as _pytest

    code = _pytest.main([__file__, "-p", "no:cacheprovider", "-v", *sys.argv[1:]])
    if code == 0:
        print("APEX2-059-R2 PASS")
    raise SystemExit(code)
