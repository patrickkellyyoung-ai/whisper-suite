"""WHISP-687: reproducible four-target Whisper microbenchmark.

Compares one identical flat integer workload on the full Whisper VM, Rust core
interpreter, generated native executable, and generated JavaScript under Node.
Compilation is reported separately from steady-state execution; every result
must match the reference checksum before timings are published.
"""
from __future__ import annotations

import argparse
import json
import os
import pytest
import shutil
import statistics
import subprocess
import sys
import time
from pathlib import Path
from typing import Callable

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

PASS_TOKEN = "WHISP-687 PASS"
DEFAULT_ITERATIONS = 2500


def workload(iterations: int) -> tuple[str, int]:
    if type(iterations) is not int or not 1 <= iterations <= 100_000:
        raise ValueError("iterations must be from 1 to 100000")
    # Keep operations within the core CLI's integer expression subset.
    source = "total = 0\n"
    for i in range(1, iterations + 1):
        source += f"total = total + {i}\n"
    source += "print(total)\n"
    return source, iterations * (iterations + 1) // 2


def _median_run(run: Callable[[], str], reps: int, expected: int) -> dict:
    times: list[float] = []
    checksum: int | None = None
    for _ in range(reps):
        start = time.perf_counter()
        output = run()
        times.append((time.perf_counter() - start) * 1000)
        value = int(output.strip())
        if checksum is not None and value != checksum:
            raise AssertionError(f"unstable checksum across repetitions: {checksum} vs {value}")
        checksum = value
        if value != expected:
            raise AssertionError(f"checksum mismatch: expected {expected}, received {value}")
    return {"median_ms": round(statistics.median(times), 4),
            "min_ms": round(min(times), 4), "reps": reps, "checksum": checksum}


def benchmark(iterations: int = DEFAULT_ITERATIONS, reps: int = 3) -> dict:
    if type(reps) is not int or not 1 <= reps <= 25:
        raise ValueError("reps must be from 1 to 25")
    source, expected = workload(iterations)
    lanes: dict[str, dict] = {}
    build_times: dict[str, float] = {}
    node = shutil.which("node")
    rust_cli = ROOT / "target" / "release" / ("whisper_core_cli.exe" if os.name == "nt" else "whisper_core_cli")
    if not rust_cli.is_file():
        rust_cli = ROOT / "target" / "debug" / ("whisper_core_cli.exe" if os.name == "nt" else "whisper_core_cli")
    if not rust_cli.is_file():
        raise RuntimeError("build whisper_core_cli first: cargo build --release --bin whisper_core_cli")
    if node is None:
        raise RuntimeError("Node.js is required for the four-target benchmark")

    work = ROOT / "target" / "whisp687_bench"
    work.mkdir(parents=True, exist_ok=True)
    wh = work / "workload.wh"
    wh.write_text(source, encoding="utf-8")
    native = work / ("workload.exe" if os.name == "nt" else "workload_native")
    js = work / "workload.js"
    try:
        from whisper_lang.vm.full_runtime import run_whisper_program

        def vm_run() -> str:
            _ret, printed, _env = run_whisper_program(source, source_path=wh, capture_stdout=True)
            return "\\n".join(printed)

        lanes["whisper_vm"] = _median_run(vm_run, reps, expected)

        def rust_run() -> str:
            result = subprocess.run([str(rust_cli), "run", str(wh)], cwd=work,
                                    capture_output=True, text=True, timeout=30, check=False)
            if result.returncode:
                raise RuntimeError(result.stderr)
            return result.stdout.strip()

        lanes["rust_core"] = _median_run(rust_run, reps, expected)

        from whisper_lang.codegen.native_compiler import build_native_exe
        start = time.perf_counter()
        build_native_exe(wh, native, release=True)
        build_times["native_compile_ms"] = round((time.perf_counter() - start) * 1000, 4)
        lanes["native_exe"] = _median_run(
            lambda: _checked_subprocess([str(native)], work), reps, expected)

        from whisper_lang.codegen.js_compiler import compile_source
        start = time.perf_counter()
        js.write_text(compile_source(source.replace("total = ", "var total = ", 1).replace("total = total + ", "total += ")), encoding="utf-8")
        build_times["javascript_compile_ms"] = round((time.perf_counter() - start) * 1000, 4)
        lanes["node_js"] = _median_run(
            lambda: _checked_subprocess([node, str(js)], work), reps, expected)

        checksums = {row["checksum"] for row in lanes.values()}
        if checksums != {expected}:
            raise AssertionError(f"cross-target checksums differ: {checksums}")
        ordered = sorted((name, data["median_ms"]) for name, data in lanes.items())
        return {
            "benchmark": "whisper_four_target_integer_accumulation",
            "workload": {"iterations": iterations, "definition": "sum(1..N)",
                         "expected_checksum": expected},
            "repetitions": reps,
            "build_timings_ms": build_times,
            "runtime_results": lanes,
            "checksums_agree": True,
            "ranking_fastest_first": [name for name, _ in ordered],
            "methodology": "in-process VM vs Rust core CLI vs native executable vs Node; compilation timings separate",
        }
    finally:
        for path in (wh, native, js, work / "workload.pdb"):
            try:
                path.unlink()
            except FileNotFoundError:
                pass
        try:
            work.rmdir()
        except OSError:
            pass


def _checked_subprocess(argv: list[str], cwd: Path) -> str:
    result = subprocess.run(argv, cwd=cwd, capture_output=True, text=True,
                            timeout=30, check=False)
    if result.returncode:
        raise RuntimeError(f"{argv[0]} failed ({result.returncode}): {result.stderr}")
    return result.stdout.strip()



def test_workload_contract_and_bounds() -> None:
    source, expected = workload(5)
    assert source.endswith("print(total)\n")
    assert expected == 15
    with pytest.raises(ValueError):
        workload(0)


def test_four_target_benchmark_reports_matching_checksums() -> None:
    report = benchmark(iterations=80, reps=1)
    assert report["checksums_agree"] is True
    assert report["workload"]["expected_checksum"] == 3240
    assert set(report["runtime_results"]) == {"whisper_vm", "rust_core", "native_exe", "node_js"}
    assert {row["checksum"] for row in report["runtime_results"].values()} == {3240}
    assert report["build_timings_ms"]["native_compile_ms"] >= 0
    assert report["build_timings_ms"]["javascript_compile_ms"] >= 0
    assert len(report["ranking_fastest_first"]) == 4


def test_repetition_bounds_are_validated() -> None:
    with pytest.raises(ValueError):
        benchmark(iterations=5, reps=0)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--iterations", type=int, default=DEFAULT_ITERATIONS)
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--reps", type=int, default=3)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args(argv)
    if args.self_test:
        import pytest as _pytest
        code = _pytest.main([str(Path(__file__).resolve()), "-q", "-p", "no:cacheprovider"])
        if code != _pytest.ExitCode.OK:
            return int(code)
        print("WHISP-687 PASS: 4-way benchmark self-tests passed")
        return 0
    report = benchmark(args.iterations, args.reps)
    encoded = json.dumps(report, indent=2)
    print(encoded)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(encoded + "\n", encoding="utf-8")
    print(f"{PASS_TOKEN}: four target checksums agree ({report['workload']['expected_checksum']})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
