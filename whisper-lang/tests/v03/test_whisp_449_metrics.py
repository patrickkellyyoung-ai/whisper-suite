import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from whisper_lang.stdlib import metrics_lib
from whisper_lang.stdlib.metrics_lib import MetricError, Metrics


def test_real_concurrent_counter_updates_are_never_lost():
    metrics = Metrics()

    def worker(_):
        for _ in range(100):
            metrics.counter("requests_total", labels={"worker": "shared"})

    with ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(worker, range(8)))
    snapshot = metrics.snapshot()
    assert snapshot["series_count"] == 1
    assert snapshot["series"][0]["value"] == 800
    assert snapshot["series"][0]["labels"] == {"worker": "shared"}


def test_histogram_boundary_counts_are_cumulative_with_implicit_infinity():
    metrics = Metrics()
    observations = [0, 0.5, 1, 2, 3]
    for value in observations:
        metrics.histogram("latency", value, buckets=(0.5, 1, 2))
    histogram = metrics.snapshot()["series"][0]
    assert histogram["count"] == len(observations) and histogram["sum"] == sum(observations)
    assert histogram["buckets"] == [
        {"le": 0.5, "count": 2}, {"le": 1.0, "count": 3},
        {"le": 2.0, "count": 4}, {"le": "+Inf", "count": 5},
    ]
    assert json.loads(metrics.export_json()) == metrics.snapshot()


def test_gauge_labels_and_export_snapshots_do_not_alias_internal_storage():
    metrics = Metrics()
    metrics.gauge("workers", -2, labels={"zone": "local", "service": "swarm"})
    metrics.gauge("workers", 1.25, labels={"service": "swarm", "zone": "local"})
    snapshot = metrics.snapshot()
    assert snapshot["series_count"] == 1 and snapshot["series"][0]["value"] == 1.25
    snapshot["series"][0]["labels"]["zone"] = "mutated"
    assert metrics.snapshot()["series"][0]["labels"]["zone"] == "local"


def test_family_conflicts_and_cardinality_limit_fail_without_partial_registration():
    metrics = Metrics(max_series=2)
    metrics.counter("jobs", labels={"queue": "one"})
    metrics.counter("jobs", labels={"queue": "two"})
    with pytest.raises(MetricError) as error:
        metrics.counter("jobs", labels={"queue": "three"})
    assert error.value.code == "SERIES_LIMIT"
    with pytest.raises(MetricError) as error:
        metrics.gauge("jobs", 5, labels={"queue": "one"})
    assert error.value.code == "SCHEMA_CONFLICT"
    with pytest.raises(MetricError):
        metrics.counter("jobs", labels={"other": "one"})
    assert metrics.snapshot()["series_count"] == 2


def test_invalid_values_buckets_and_overflow_leave_metrics_valid():
    metrics = Metrics()
    metrics.counter("large", 1e308)
    with pytest.raises(MetricError):
        metrics.counter("large", 1e308)
    assert metrics.snapshot()["series"][0]["value"] == 1e308
    metrics.histogram("large_hist", 1e308, buckets=(1,))
    with pytest.raises(MetricError):
        metrics.histogram("large_hist", 1e308, buckets=(1,))
    histogram = next(item for item in metrics.snapshot()["series"] if item["name"] == "large_hist")
    assert histogram["count"] == 1 and histogram["sum"] == 1e308
    for value in (float("nan"), float("inf"), True):
        with pytest.raises(MetricError):
            metrics.gauge("invalid", value)
    with pytest.raises(MetricError):
        metrics.counter("large", -1)
    with pytest.raises(MetricError):
        metrics.histogram("bad", 1, buckets=(2, 1))
    with pytest.raises(MetricError):
        metrics.histogram("large_hist", 1, buckets=(2,))
    assert "NaN" not in metrics.export_json()


def test_real_whisper_vm_calls_public_metrics_api_via_explicit_module_binding():
    from whisper_lang.frontend.parser import parse_program
    from whisper_lang.vm.interpreter import WhisperInterpreter

    source = '''
fn main(metrics):
    let registry = metrics.Metrics()
    registry.counter("runs", 2)
    registry.gauge("workers", 3)
    return registry.snapshot()["series_count"]
'''
    interpreter = WhisperInterpreter(parse_program(source))
    assert interpreter.call("main", [metrics_lib]) == 2


def test_module_level_helpers_export_real_registered_values():
    metrics_lib.counter("test449_runs", 2)
    metrics_lib.gauge("test449_workers", 3)
    metrics_lib.histogram("test449_latency", 0.1, buckets=(0.1, 1))
    records = {item["name"]: item for item in json.loads(metrics_lib.export_json())["series"]}
    assert records["test449_runs"]["value"] == 2
    assert records["test449_workers"]["value"] == 3
    assert records["test449_latency"]["count"] == 1


def main() -> int:
    result = pytest.main([__file__, "-q"])
    if result == 0:
        print("WHISP_449_TESTS_OK")
    return result


if __name__ == "__main__":
    raise SystemExit(main())
