"""End-to-end benchmark: the same computation in `.wh` and in Python (WHISP2-114-R2).

Task: S(n) = sum of i*i for i in 0..n-1. Each size is computed by
  * a `.wh` program run through the real Whisper CLI (`python -m whisper_lang.cli.main run`),
  * a Python loop written to mirror the `.wh` program,
and both results are checked against the closed form (n-1)*n*(2n-1)/6. A timing is
reported only when both answers are correct, so speed is never reported for a wrong result.

Timings include process start-up for the `.wh` run, which is part of what a user
pays when running a `.wh` file, and exclude it for Python, which runs in-process.
That asymmetry is stated in the report, not hidden.

Usage:
  python -I bench_swarm_wh.py          self-check, prints WHISP2_114_OK
  python -I bench_swarm_wh.py bench    prints a table for the default sizes
"""
from __future__ import annotations

import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Optional

PASS_TOKEN = "WHISP2_114_OK"
PROJECT_ROOT = Path(r"C:\Users\Kelly\Desktop\Projects\whisper_lang")
MAX_N = 20_000
DEFAULT_SIZES = (100, 1_000, 5_000)


class BenchError(ValueError):
    """Raised for invalid sizes or a `.wh` run that does not produce an integer."""


def closed_form(n: int) -> int:
    """Sum of i*i for i in 0..n-1, computed without a loop."""
    return (n - 1) * n * (2 * n - 1) // 6 if n > 0 else 0


def validate_n(n: int) -> int:
    if not isinstance(n, int) or isinstance(n, bool):
        raise BenchError("n must be an integer")
    if n < 0 or n > MAX_N:
        raise BenchError(f"n must be between 0 and {MAX_N}")
    return n


def wh_program(n: int) -> str:
    validate_n(n)
    return (
        "fn main() -> i32:\n"
        "    let total = 0\n"
        "    let i = 0\n"
        f"    while i < {n}:\n"
        "        total = total + i * i\n"
        "        i = i + 1\n"
        "    print(total)\n"
        "    return 0\n"
    )


def python_sum(n: int) -> int:
    validate_n(n)
    total = 0
    i = 0
    while i < n:
        total = total + i * i
        i = i + 1
    return total


def run_wh(n: int, project_root: Path = PROJECT_ROOT) -> tuple[int, float]:
    """Run the `.wh` program for n through the CLI. Returns (printed integer, seconds)."""
    source = wh_program(n)
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        path = Path(tmp) / f"sum_{n}.wh"
        path.write_text(source, encoding="utf-8")
        started = time.perf_counter()
        run = subprocess.run(
            [sys.executable, "-m", "whisper_lang.cli.main", "run", str(path)],
            cwd=str(project_root), capture_output=True, text=True, timeout=600, check=False,
        )
        elapsed = time.perf_counter() - started
    if run.returncode != 0:
        raise BenchError(f"`.wh` run failed for n={n}: {run.stderr.strip()[-300:] or run.stdout.strip()[-300:]}")
    lines = [line.strip() for line in run.stdout.splitlines() if line.strip()]
    if not lines:
        raise BenchError(f"`.wh` run printed nothing for n={n}")
    try:
        value = int(lines[-1])
    except ValueError as exc:
        raise BenchError(f"`.wh` output is not an integer: {lines[-1]!r}") from exc
    return value, elapsed


def run_python(n: int) -> tuple[int, float]:
    started = time.perf_counter()
    value = python_sum(n)
    return value, time.perf_counter() - started


def bench(sizes=DEFAULT_SIZES, project_root: Path = PROJECT_ROOT) -> list[dict]:
    rows = []
    for n in sizes:
        expected = closed_form(validate_n(n))
        wh_value, wh_seconds = run_wh(n, project_root)
        py_value, py_seconds = run_python(n)
        match = wh_value == expected and py_value == expected
        rows.append({
            "n": n,
            "expected": expected,
            "wh": wh_value,
            "python": py_value,
            "match": match,
            "wh_seconds": round(wh_seconds, 3),
            "python_seconds": round(py_seconds, 6),
        })
        if not match:
            raise BenchError(f"answers disagree at n={n}: expected {expected}, `.wh` {wh_value}, python {py_value}")
    return rows


def _self_check() -> None:
    for n in (0, 1, 2, 10, 100):
        assert python_sum(n) == closed_form(n), n
    value, _seconds = run_wh(10)
    assert value == 285, value
    rows = bench(sizes=(100, 500))
    assert all(row["match"] for row in rows), rows
    print(PASS_TOKEN + ": `.wh` and Python agree with the closed form at every benchmarked size")


def main(argv: Optional[list[str]] = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    if not args:
        _self_check()
        return 0
    if args[0] == "bench":
        print(f"{'n':>8} {'expected':>22} {'.wh s':>10} {'python s':>12} {'match':>6}")
        for row in bench():
            print(f"{row['n']:>8} {row['expected']:>22} {row['wh_seconds']:>10} {row['python_seconds']:>12} {str(row['match']):>6}")
        return 0
    raise SystemExit("usage: bench_swarm_wh.py [bench]")


if __name__ == "__main__":
    raise SystemExit(main())
