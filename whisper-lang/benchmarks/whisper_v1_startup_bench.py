"""WHISP-688: measure Whisper compile/build time and program startup latency.

Runs the installed-in-repository CLI as child processes so reported timings
include real process boundaries. Build output is the current standalone Python
subset artifact; this does not claim to measure Rust/native compilation.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import statistics
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PASS_TOKEN = "WHISP-688 PASS"
DEFAULT_REPEATS = 5
SAMPLE_SOURCE = "let answer = 6 * 7\nprint(answer)\n"


def _validate_repeats(repeats: int) -> int:
    if type(repeats) is not int or not 1 <= repeats <= 25:
        raise ValueError("repeats must be an integer from 1 through 25")
    return repeats


def _median_ms(samples: list[float]) -> dict:
    ordered = sorted(samples)
    return {
        "samples_ms": [round(value, 4) for value in samples],
        "min_ms": round(ordered[0], 4),
        "median_ms": round(statistics.median(samples), 4),
        "p95_ms": round(ordered[math.ceil(len(ordered) * 0.95) - 1], 4),
        "max_ms": round(ordered[-1], 4),
    }


def _timed_process(argv: list[str], *, cwd: Path, timeout: float = 30) -> tuple[float, str]:
    start = time.perf_counter_ns()
    result = subprocess.run(argv, cwd=cwd, capture_output=True, text=True,
                            timeout=timeout, check=False)
    elapsed_ms = (time.perf_counter_ns() - start) / 1_000_000
    if result.returncode:
        raise RuntimeError(
            f"command failed ({result.returncode}): {' '.join(argv)}\n{result.stderr[-1200:]}"
        )
    return elapsed_ms, result.stdout.strip()


def benchmark(repeats: int = DEFAULT_REPEATS) -> dict:
    """Return reproducible build and cold-process startup measurements."""
    repeats = _validate_repeats(repeats)
    work = ROOT / "target" / "whisp688_startup_bench"
    work.mkdir(parents=True, exist_ok=True)
    source_path = work / "startup_sample.wh"
    artifact_path = work / "startup_sample.py"
    source_path.write_text(SAMPLE_SOURCE, encoding="utf-8")
    cli = [sys.executable, "-m", "whisper_lang.cli.main"]
    build_samples: list[float] = []
    cli_start_samples: list[float] = []
    artifact_start_samples: list[float] = []
    build_output = cli_output = artifact_output = ""

    for _ in range(repeats):
        elapsed, build_output = _timed_process(
            cli + ["build", str(source_path), "--output", str(artifact_path)], cwd=ROOT
        )
        build_samples.append(elapsed)
        if not artifact_path.is_file() or not artifact_path.read_text(encoding="utf-8").strip():
            raise RuntimeError("Whisper CLI build did not produce a non-empty Python artifact")

    artifact_hash = hashlib.sha256(artifact_path.read_bytes()).hexdigest()
    for _ in range(repeats):
        elapsed, cli_output = _timed_process(cli + ["--version"], cwd=ROOT)
        cli_start_samples.append(elapsed)
        elapsed, artifact_output = _timed_process([sys.executable, str(artifact_path)], cwd=ROOT)
        artifact_start_samples.append(elapsed)
        if artifact_output != "42":
            raise RuntimeError(f"compiled program returned {artifact_output!r}; expected '42'")

    return {
        "schema": "whisper.v1.startup-benchmark/v1",
        "benchmark": "compile-time-and-startup-latency",
        "python": sys.version.split()[0],
        "platform": sys.platform,
        "clock": "perf_counter_ns",
        "repeats": repeats,
        "workload": {
            "source_bytes": len(SAMPLE_SOURCE.encode("utf-8")),
            "source_sha256": hashlib.sha256(SAMPLE_SOURCE.encode("utf-8")).hexdigest(),
            "expected_program_output": "42",
            "built_artifact_sha256": artifact_hash,
        },
        "measurements": {
            "whisper_cli_build_process": _median_ms(build_samples),
            "whisper_cli_version_startup": _median_ms(cli_start_samples),
            "compiled_python_program_startup": _median_ms(artifact_start_samples),
        },
        "verification": {
            "build_command_output": build_output,
            "cli_version_output": cli_output,
            "program_output": artifact_output,
            "program_output_matches_expected": artifact_output == "42",
            "scope": "Build timing includes Python process startup and CLI dispatch. Startup measurements are fresh subprocesses. The build backend emits standalone Python; native Rust compilation is not measured.",
        },
    }


def test_input_validation() -> None:
    assert _validate_repeats(1) == 1
    for invalid in (0, 26, True, 1.5):
        try:
            _validate_repeats(invalid)
        except ValueError:
            continue
        raise AssertionError(f"invalid repeats value accepted: {invalid!r}")


def test_real_build_and_startup_measurements() -> None:
    report = benchmark(repeats=1)
    assert report["verification"]["program_output_matches_expected"]
    assert report["verification"]["program_output"] == "42"
    assert report["workload"]["built_artifact_sha256"]
    assert set(report["measurements"]) == {
        "whisper_cli_build_process", "whisper_cli_version_startup",
        "compiled_python_program_startup",
    }
    assert all(row["median_ms"] > 0 for row in report["measurements"].values())


def _self_test() -> int:
    import pytest
    result = pytest.main([str(Path(__file__).resolve()), "-q", "-p", "no:cacheprovider"])
    if result != pytest.ExitCode.OK:
        return int(result)
    print(f"{PASS_TOKEN}: build and startup measurements verified")
    return 0


def main(argv: list[str] | None = None) -> int:
    args_in = sys.argv[1:] if argv is None else argv
    if "-v" in args_in or "--self-test" in args_in:
        return _self_test()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repeats", type=int, default=DEFAULT_REPEATS)
    parser.add_argument("--out", type=Path, help="also write the JSON report to this path")
    args = parser.parse_args(args_in)
    report = benchmark(args.repeats)
    encoded = json.dumps(report, indent=2)
    print(encoded)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(encoded + "\n", encoding="utf-8")
    print(f"{PASS_TOKEN}: build and startup measurements verified")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
