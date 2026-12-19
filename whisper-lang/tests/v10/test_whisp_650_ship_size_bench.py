"""Measure a genuinely compiled .wh program and verify persisted reports."""
import hashlib
from importlib.util import module_from_spec, spec_from_file_location
import json
from pathlib import Path
import subprocess
import sys

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
SCRIPT = ROOT / "benchmarks" / "ship_size_bench.py"
spec = spec_from_file_location("whisp_650_bench", SCRIPT)
module = module_from_spec(spec)
spec.loader.exec_module(module)


def sample(tmp_path):
    source = tmp_path / "actual.wh"
    source.write_text("fn main():\n    let answer = 6 * 7\n    print(answer)\n")
    return source


def test_real_native_build_binary_size_and_fresh_process_samples(tmp_path):
    source = sample(tmp_path)
    report = module.benchmark_native(source, tmp_path / "artifacts", repeats=3, expected_stdout=b"42\n")
    binary = Path(report["binary"])
    assert report["stdout"] == "42\n" and report["last_exit_code"] == 0
    assert report["binary_bytes"] == binary.stat().st_size
    assert report["binary_sha256"] == hashlib.sha256(binary.read_bytes()).hexdigest()
    samples = report["fresh_process"]["samples_ns"]
    assert len(samples) == 3 and all(value > 0 for value in samples)
    assert report["fresh_process"]["min_ns"] == min(samples)
    assert report["build_ns"] > 0 and "caches not flushed" in report["scope"]


def test_real_cli_persists_identical_json_report(tmp_path):
    source = sample(tmp_path)
    output = tmp_path / "report.json"
    run = subprocess.run([sys.executable, str(SCRIPT), str(source), "--work-dir", str(tmp_path / "artifacts"),
                          "--output", str(output), "--runs", "2"], cwd=ROOT,
                         capture_output=True, text=True, check=True, timeout=60)
    report = json.loads(run.stdout)
    assert json.loads(output.read_text()) == report
    assert report["repeats"] == 2 and report["stdout"] == "42\n"
    assert Path(report["binary"]).is_file()


def test_invalid_runs_and_wrong_native_output_cannot_pass(tmp_path):
    source = sample(tmp_path)
    with pytest.raises(ValueError):
        module.benchmark_native(source, tmp_path / "out", repeats=0)
    with pytest.raises(ValueError, match="stdout mismatch"):
        module.benchmark_native(source, tmp_path / "out", repeats=1, expected_stdout=b"wrong\n")


def main():
    code = pytest.main([__file__, "-q"])
    if code == 0:
        print("WHISP-650 PASS")
    return int(code)


if __name__ == "__main__":
    raise SystemExit(main())
