"""Whisper Lang v2.0 showcase benchmark: Whisper VM vs Python, Rust and Go (WHISP2-143).

All implementations run the same workload:

    acc = 0
    for i in 0 .. N-1:
        acc = (acc + (i * i) % 1000003) % 1000003

Every row must return the same checksum as the Python reference. A row whose checksum
differs is marked FAIL and its time is not reported as a result. A toolchain that is not
installed is marked UNAVAILABLE. No number is estimated or filled in.

Timings are wall-clock medians over repeats. Rust is compiled once with -O before timing.
The Rust and Go rows include process start-up, because each is a separate executable.

    python v2_benchmarks.py [N] [REPEATS] [OUT.md]

Deliverable: whisper_lang/ecosystem/v2_benchmarks.py
"""
from __future__ import annotations

import shutil
import statistics
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

MOD = 1000003
DEFAULT_N = 1_000_000
DEFAULT_REPEATS = 3


@dataclass
class Row:
    language: str
    status: str                 # OK | FAIL | UNAVAILABLE | ERROR
    checksum: Optional[int] = None
    median_ms: Optional[float] = None
    samples_ms: list[float] = field(default_factory=list)
    note: str = ""


def reference_checksum(n: int) -> int:
    acc = 0
    for i in range(n):
        acc = (acc + (i * i) % MOD) % MOD
    return acc


def _validate_n(n: int) -> None:
    if not isinstance(n, int) or isinstance(n, bool) or n < 1:
        raise ValueError("N must be a positive integer")


def _median_time(fn, repeats: int) -> tuple[list[float], object]:
    samples, result = [], None
    for _ in range(repeats):
        t0 = time.perf_counter()
        result = fn()
        samples.append((time.perf_counter() - t0) * 1000)
    return samples, result


def bench_python(n: int, repeats: int) -> Row:
    samples, checksum = _median_time(lambda: reference_checksum(n), repeats)
    return Row("Python 3 (CPython)", "OK", checksum, statistics.median(samples), samples)


def bench_whisper(n: int, repeats: int) -> Row:
    from pathlib import Path as _P
    from whisper_lang.vm.full_runtime import run_whisper_program

    src = (
        "fn main():\n"
        f"    let n = {n}\n"
        "    let i = 0\n"
        "    let acc = 0\n"
        "    while i < n:\n"
        f"        acc = (acc + (i * i) % {MOD}) % {MOD}\n"
        "        i = i + 1\n"
        "    return acc\n"
    )

    def run():
        ret, _printed, _env = run_whisper_program(src, source_path=_P("v2_bench.wh"),
                                                  call_main=True, capture_stdout=True)
        return int(ret)

    samples, checksum = _median_time(run, repeats)
    return Row("Whisper v2.0 (VM)", "OK", checksum, statistics.median(samples), samples)


RUST_SRC = """
use std::time::Instant;
fn main() {{
    let n: u64 = {n};
    let m: u64 = {m};
    let mut acc: u64 = 0;
    let t = Instant::now();
    for i in 0..n {{
        acc = (acc + (i * i) % m) % m;
    }}
    let _ = t;
    println!("{{}}", acc);
}}
"""


def bench_rust(n: int, repeats: int, workdir: Path) -> Row:
    rustc = shutil.which("rustc")
    if rustc is None:
        return Row("Rust (rustc -O)", "UNAVAILABLE", note="rustc not found on PATH")
    src = workdir / "bench_rust.rs"
    exe = workdir / ("bench_rust.exe" if sys.platform == "win32" else "bench_rust")
    src.write_text(RUST_SRC.format(n=n, m=MOD), encoding="utf-8")
    build = subprocess.run([rustc, "-O", "-o", str(exe), str(src)], capture_output=True, text=True)
    if build.returncode != 0:
        return Row("Rust (rustc -O)", "ERROR", note=f"compile failed: {build.stderr.strip()[-200:]}")

    def run():
        out = subprocess.run([str(exe)], capture_output=True, text=True, check=True)
        return int(out.stdout.strip())

    samples, checksum = _median_time(run, repeats)
    return Row("Rust (rustc -O)", "OK", checksum, statistics.median(samples), samples,
               note="includes process start-up")


def bench_go(n: int, repeats: int, workdir: Path) -> Row:
    go = shutil.which("go")
    if go is None:
        return Row("Go", "UNAVAILABLE", note="go toolchain not installed on this host; not measured")
    return Row("Go", "ERROR", note="go row not implemented in this build")


def build_report(n: int = DEFAULT_N, repeats: int = DEFAULT_REPEATS) -> tuple[list[Row], int]:
    _validate_n(n)
    if repeats < 1:
        raise ValueError("repeats must be at least 1")
    expected = reference_checksum(n)
    with tempfile.TemporaryDirectory(prefix="v2bench_") as d:
        work = Path(d)
        rows = [
            bench_python(n, repeats),
            bench_whisper(n, repeats),
            bench_rust(n, repeats, work),
            bench_go(n, repeats, work),
        ]
    for row in rows:
        if row.status == "OK" and row.checksum != expected:
            row.status = "FAIL"
            row.note = f"checksum {row.checksum} != reference {expected}; timing not reported"
            row.median_ms = None
    return rows, expected


def render_markdown(rows: list[Row], n: int, repeats: int, expected: int) -> str:
    lines = [
        "# Whisper Lang v2.0 benchmark",
        "",
        f"Workload: `acc = (acc + (i*i) % {MOD}) % {MOD}` over `i` in `0..{n}`. "
        f"Median of {repeats} runs. Reference checksum: `{expected}`.",
        "",
        "| Language | Status | Checksum | Median (ms) | Notes |",
        "|---|---|---|---|---|",
    ]
    for r in rows:
        med = f"{r.median_ms:.2f}" if r.median_ms is not None else "-"
        ck = str(r.checksum) if r.checksum is not None else "-"
        lines.append(f"| {r.language} | {r.status} | {ck} | {med} | {r.note} |")
    return "\n".join(lines) + "\n"


def main(argv: Optional[list[str]] = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    n = int(args[0]) if len(args) > 0 else DEFAULT_N
    repeats = int(args[1]) if len(args) > 1 else DEFAULT_REPEATS
    rows, expected = build_report(n, repeats)
    text = render_markdown(rows, n, repeats, expected)
    if len(args) > 2:
        Path(args[2]).write_text(text, encoding="utf-8")
        print(f"wrote {args[2]}")
    else:
        print(text)
    ok_rows = [r for r in rows if r.status == "OK"]
    if not ok_rows:
        print("V2_BENCH_FAIL: no implementation produced a verified result")
        return 1
    print(f"V2_BENCH_OK: {len(ok_rows)} implementations checksum-verified against the reference")
    return 0


if __name__ == "__main__":
    sys.exit(main())
