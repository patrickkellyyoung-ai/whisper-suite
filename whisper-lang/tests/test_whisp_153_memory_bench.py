import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from benchmarks import whisp_mem_bench as benchmark


def test_real_allocations_native_rss_and_zero_retention_across_multiple_scopes():
    report = benchmark.run_benchmark(iterations=3, objects=8, bytes_per_object=131_072)
    stats = report["managed_stats"]
    assert stats["allocated"] == stats["freed"] == 24
    assert stats["live_objects"] == stats["live_bytes"] == stats["live_references"] == 0
    assert stats["peak_bytes"] == 1_048_576
    for cycle in report["cycles"]:
        assert cycle["payload_checksum"] == sum(range(8)) * 131_072
        assert cycle["live_payload_bytes"] == 1_048_576 and cycle["live_objects_during"] == 8
        assert cycle["retained_payload_objects_after"] == 0
        memory = cycle["allocated_memory"]
        assert memory["process_peak_rss_bytes"] >= memory["rss_bytes"] > 0
    assert "process-lifetime" in report["rss_source"]


def test_real_external_alias_leak_is_detected_even_when_managed_counts_are_zero(monkeypatch):
    retained = []
    original = benchmark.MemoryTracker

    class AliasingTracker(original):
        def allocate(self, value, **kwargs):
            retained.append(value)
            return super().allocate(value, **kwargs)

    monkeypatch.setattr(benchmark, "MemoryTracker", AliasingTracker)
    try:
        with pytest.raises(RuntimeError, match="remain alive"):
            benchmark.run_benchmark(iterations=1, objects=2, bytes_per_object=4096)
    finally:
        retained.clear()


def test_cli_writes_actual_report_and_pass_token(tmp_path):
    output = tmp_path / "measured.json"
    result = subprocess.run(
        [sys.executable, str(ROOT / "benchmarks" / "whisp_mem_bench.py"),
         "--iterations", "1", "--objects", "4", "--bytes-per-object", "8192", "--output", str(output)],
        cwd=tmp_path, capture_output=True, text=True, timeout=20,
    )
    assert result.returncode == 0, result.stderr
    assert "WHISP_153_OK" in result.stdout
    report = json.loads(output.read_text(encoding="utf-8"))
    assert report["managed_stats"]["allocated"] == report["managed_stats"]["freed"] == 4
    assert report["cycles"][0]["payload_checksum"] == 6 * 8192


@pytest.mark.parametrize("kwargs", [
    {"iterations": 0}, {"objects": -1}, {"bytes_per_object": True},
    {"objects": 4096, "bytes_per_object": 1_048_576},
])
def test_unbounded_or_invalid_workloads_fail_before_allocation(kwargs):
    with pytest.raises(ValueError):
        benchmark.run_benchmark(**kwargs)


def main() -> int:
    result = pytest.main([__file__, "-q"])
    if result == 0:
        print("WHISP_153_TESTS_OK")
    return result


if __name__ == "__main__":
    raise SystemExit(main())
