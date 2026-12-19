import hashlib
import importlib.util
import json
import statistics
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "benchmarks" / "whisp_compile_bench.py"
SPEC = importlib.util.spec_from_file_location("whisp_151_benchmark", SCRIPT)
BENCH = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(BENCH)


@pytest.mark.parametrize("count", [1, 7, 32])
def test_measured_compiler_outputs_execute_correctly_for_changed_inputs(count, tmp_path):
    source = BENCH.sample_source(count)
    report, emitted = BENCH.benchmark(source, repeats=3, warmup=1)
    artifact = tmp_path / "actual_whisper_build.py"
    artifact.write_text(emitted, encoding="utf-8")
    executed = subprocess.run(
        [sys.executable, "-c", "import runpy,sys;print(runpy.run_path(sys.argv[1])['total'])", str(artifact)],
        capture_output=True, text=True, timeout=20,
    )
    assert executed.returncode == 0, executed.stderr
    assert executed.stdout.strip() == str(count ** 2)
    assert report["outputs"]["artifact_sha256"] == hashlib.sha256(emitted.encode("utf-8")).hexdigest()
    assert report["source"]["sha256"] == hashlib.sha256(source.encode("utf-8")).hexdigest()
    assert report["outputs"]["tokens"] > count and report["outputs"]["statements"] >= count
    for phase in report["phases"].values():
        samples = phase["samples_ns"]
        assert len(samples) == 3 and all(isinstance(value, int) and value > 0 for value in samples)
        assert phase["min_ns"] == min(samples) and phase["max_ns"] == max(samples)
        assert phase["median_ns"] == statistics.median(samples)
        assert phase["mean_ns"] == statistics.fmean(samples)
        assert phase["p95_ns"] == max(samples)
    assert report["timings_additive"] is False
    assert "NOT native" in report["backend"]
    print("real measured compiler artifact:", count, "inputs ->", executed.stdout.strip())


def test_cli_reads_actual_source_and_reports_raw_measured_samples(tmp_path):
    filename = tmp_path / "input.wh"
    source = BENCH.sample_source(5)
    filename.write_text(source, encoding="utf-8")
    child = subprocess.run([sys.executable, str(SCRIPT), "--source", str(filename),
                            "--repeats", "2", "--warmup", "0"],
                           capture_output=True, text=True, timeout=20)
    assert child.returncode == 0, child.stderr
    report = json.loads(child.stdout)
    assert report["repeats"] == 2 and report["warmup"] == 0
    assert report["source"]["bytes"] == len(source.encode("utf-8"))
    assert all(len(phase["samples_ns"]) == 2 for phase in report["phases"].values())


def test_invalid_inputs_and_compiler_errors_do_not_produce_success_reports():
    for repeats in (0, -1, True, 2.5, 10001):
        with pytest.raises(ValueError, match="repeats"):
            BENCH.benchmark(BENCH.sample_source(), repeats=repeats)
    with pytest.raises(ValueError, match="warmup"):
        BENCH.benchmark(BENCH.sample_source(), warmup=-1)
    with pytest.raises(ValueError, match="source"):
        BENCH.benchmark("")
    with pytest.raises(ValueError, match="Compiler validation"):
        BENCH.benchmark("let x = missing_whisp_151_value + 1\n")
    with pytest.raises(ValueError, match="statements"):
        BENCH.sample_source(0)
