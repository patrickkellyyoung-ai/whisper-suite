"""WHISP-423 acceptance: benchmark runs; lazy/bridge overhead under 25ms."""
import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "benchmarks") not in sys.path:
    sys.path.insert(0, str(ROOT / "benchmarks"))

from pyimport_overhead_bench import BUDGET_MS, run_benchmark  # noqa: E402


def test_benchmark_within_budget():
    report = run_benchmark(reps=3)
    assert report["benchmark"] == "pyimport_startup_overhead"
    legs = report["legs"]
    assert set(legs) == {"baseline", "bridge_import", "eager_pyimport", "lazy_pyimport"}
    for leg in legs.values():
        assert leg["median_ms"] > 0 and leg["reps"] == 3
    assert legs["bridge_import"]["overhead_vs_baseline_ms"] < BUDGET_MS
    assert legs["lazy_pyimport"]["overhead_vs_baseline_ms"] < BUDGET_MS
    # Eager import is measured and reported (not gated), must be sane.
    assert legs["eager_pyimport"]["median_ms"] > 0
    assert report["lazy_proxy_creation_ms_per_proxy"] < BUDGET_MS
    assert report["within_budget"] is True


def test_cli_json_and_pass_token(tmp_path):
    out = tmp_path / "report.json"
    proc = subprocess.run(
        [sys.executable, str(ROOT / "benchmarks" / "pyimport_overhead_bench.py"),
         "--reps", "3", "--json", "--out", str(out)],
        cwd=str(ROOT), capture_output=True, text=True, timeout=900,
        stdin=subprocess.DEVNULL)
    assert proc.returncode == 0, proc.stderr[-1500:]
    assert "WHISP-423 PASS" in proc.stdout
    saved = json.loads(out.read_text(encoding="utf-8"))
    assert saved["within_budget"] is True
    assert saved["legs"]["lazy_pyimport"]["overhead_vs_baseline_ms"] < BUDGET_MS


if __name__ == "__main__":
    rc = pytest.main([__file__, "-v"])
    if rc == 0:
        print("PASS: subprocess cold-start overheads measured; lazy path within 25ms budget")
        print("WHISP-423 PASS: PyImport startup latency benchmark (<25ms overhead)")
    raise SystemExit(rc)
