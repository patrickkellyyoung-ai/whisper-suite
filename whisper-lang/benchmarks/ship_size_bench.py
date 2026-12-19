"""Measure actual native builds, physical binary size, and fresh-process runs.

Process timing includes spawn, program work and output capture. OS/filesystem
caches are not flushed: this is not a guaranteed cold-page-cache measurement.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from benchmarks.whisp_compile_bench import bounded_integer, measure
from whisper_lang.codegen.native_compiler import build_native_exe
from whisper_lang.stdlib.fs import Err
from whisper_lang.stdlib.fs_v2 import write_atomic
from whisper_lang.stdlib.os_lib import run_capture
from whisper_lang.tools.size_report import size_report


def benchmark_native(source: str | Path, work_dir: str | Path, *, repeats: int = 5,
                     release: bool = True, expected_stdout: bytes | None = None) -> dict:
    bounded_integer(repeats, "repeats", 1, 1000)
    if type(release) is not bool:
        raise ValueError("release must be boolean")
    if expected_stdout is not None and not isinstance(expected_stdout, bytes):
        raise TypeError("expected_stdout must be bytes")
    source = Path(source).resolve()
    if source.suffix != ".wh":
        raise ValueError("benchmark input must be a .wh program")
    source_bytes = source.read_bytes()
    work = Path(work_dir).resolve()
    work.mkdir(parents=True, exist_ok=True)
    binary = work / (source.stem + (".exe" if sys.platform == "win32" else ""))
    started = time.perf_counter_ns()
    build_native_exe(source, binary, release=release)
    build_ns = time.perf_counter_ns() - started
    observed = expected_stdout
    def fresh_process():
        nonlocal observed
        result = run_capture([str(binary)], cwd=work, timeout_s=10, check=True)
        if observed is None:
            observed = result.stdout
        if result.stdout != observed:
            raise ValueError(f"native stdout mismatch: expected {observed!r}, got {result.stdout!r}")
        return result
    timing, result = measure(fresh_process, repeats, 0)
    sizes = size_report(binary)
    return {
        "schema": "whisper.native-size-benchmark/v1",
        "scope": "native build and fresh-process spawn+execution+capture; OS caches not flushed",
        "source": str(source), "source_sha256": hashlib.sha256(source_bytes).hexdigest(),
        "binary": str(binary), "binary_bytes": sizes.bytes, "binary_format": sizes.format,
        "binary_sha256": hashlib.sha256(binary.read_bytes()).hexdigest(),
        "release": release, "build_ns": build_ns, "repeats": repeats,
        "fresh_process": timing, "last_exit_code": result.exit_code,
        "stdout": result.stdout_text(), "stdout_sha256": hashlib.sha256(result.stdout).hexdigest(),
        "stderr": result.stderr_text(),
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--work-dir", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--runs", type=int, default=5)
    parser.add_argument("--debug", action="store_true")
    parser.add_argument("--expected-stdout")
    args = parser.parse_args(argv)
    if args.output.resolve() == args.source.resolve():
        parser.error("report output must not overwrite the source")
    expected = args.expected_stdout.encode("utf-8") if args.expected_stdout is not None else None
    report = benchmark_native(args.source, args.work_dir, repeats=args.runs, release=not args.debug,
                              expected_stdout=expected)
    if args.output.resolve() == Path(report["binary"]).resolve():
        parser.error("report output must not overwrite the native binary")
    encoded = json.dumps(report, indent=2, ensure_ascii=True) + "\n"
    result = write_atomic(args.output, encoded)
    if isinstance(result, Err):
        raise OSError(f"benchmark report write failed: {result.error}")
    print(encoded, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
