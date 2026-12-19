"""WHISP-154: honest cross-language comparison (Whisper vs Python vs Rust).

Runs one workload — ``sum(i*i for i in 1..N) mod 1_000_000_007`` — on three
legs and publishes *all* results, wins and losses alike:

* **Whisper:** the subset interpreter evaluates one generated arithmetic
  expression (``1*1 + 2*2 + ...``) per repetition. Parse+evaluate cost is
  included; noted in ``methodology``.
* **Python:** a plain loop with the same integer arithmetic.
* **Rust (native):** a single-file Rust program compiled with ``rustc -O``
  at benchmark time, looping in native code. Skipped honestly (``null``
  timings + reason) when rustc is unavailable — never estimated.

Checksums must agree across every leg that ran; a mismatch fails the
benchmark instead of publishing a winner. Report is JSON + a Markdown
table; ``main()`` prints both and exits nonzero on checksum mismatch.
"""
from __future__ import annotations

import argparse
import json
import platform
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

MOD = 1_000_000_007
WORKLOAD_N = 200


# --- workloads ---------------------------------------------------------------------

def _whisper_expr(n: int) -> str:
    return " + ".join(f"{i}*{i}" for i in range(1, n + 1)) + f" % {MOD}"


def run_whisper(reps: int) -> tuple[list[float], int]:
    from whisper_lang.cli.main import run_source
    src = f"print({_whisper_expr(WORKLOAD_N)})\n"
    times, checksum = [], None
    for _ in range(reps):
        t0 = time.perf_counter()
        out, _env = run_source(src, {})
        times.append((time.perf_counter() - t0) * 1000.0)
        checksum = int(out[0])
    return times, checksum


def run_python(reps: int) -> tuple[list[float], int]:
    times, checksum = [], None
    for _ in range(reps):
        t0 = time.perf_counter()
        total = 0
        for i in range(1, WORKLOAD_N + 1):
            total = (total + i * i) % MOD
        times.append((time.perf_counter() - t0) * 1000.0)
        checksum = total
    return times, checksum


_RUST_SRC = """
fn main() {
    const MOD: i64 = 1_000_000_007;
    let n: i64 = %d;
    let reps: i64 = %d;
    let mut checksum: i64 = 0;
    for _ in 0..reps {
        let mut total: i64 = 0;
        for i in 1..=n {
            total = (total + i.wrapping_mul(i)) %% MOD;
        }
        checksum = total;
    }
    println!("{}", checksum);
}
"""


def run_rust(reps: int, tmp: Path) -> tuple[list[float], int] | tuple[None, str]:
    rustc = shutil.which("rustc")
    if rustc is None:
        return None, "rustc not found on PATH"
    src = tmp / "bench_main.rs"
    src.write_text(_RUST_SRC % (WORKLOAD_N, reps), encoding="utf-8")
    exe = tmp / ("bench_main.exe" if os_name_is_windows() else "bench_main")
    build = subprocess.run([rustc, "-O", str(src), "-o", str(exe)],
                           capture_output=True, text=True, timeout=600,
                           stdin=subprocess.DEVNULL)
    if build.returncode != 0:
        return None, f"rustc build failed: {build.stderr[-500:]}"
    times = []
    checksum = None
    for _ in range(reps):
        t0 = time.perf_counter()
        proc = subprocess.run([str(exe)], capture_output=True, text=True, timeout=120,
                              stdin=subprocess.DEVNULL)
        times.append((time.perf_counter() - t0) * 1000.0)
        if proc.returncode != 0:
            return None, f"rust binary exited {proc.returncode}: {proc.stderr[-300:]}"
        checksum = int(proc.stdout.strip())
    return times, checksum


def os_name_is_windows() -> bool:
    return sys.platform.startswith("win")


# --- report ---------------------------------------------------------------------------

def _stats(times: list[float]) -> dict:
    med = statistics.median(times)
    return {"median_ms": round(med, 4), "min_ms": round(min(times), 4),
            "reps": len(times), "ops_per_sec": round(1000.0 / med, 2) if med > 0 else None}


def run_benchmark(reps: int = 5) -> dict:
    results: dict[str, dict] = {}
    checksums: dict[str, int] = {}
    w_times, w_sum = run_whisper(reps)
    results["whisper"] = {**_stats(w_times), "checksum": w_sum}
    checksums["whisper"] = w_sum
    p_times, p_sum = run_python(reps)
    results["python"] = {**_stats(p_times), "checksum": p_sum}
    checksums["python"] = p_sum
    with tempfile.TemporaryDirectory() as td:
        r_times, r_val = run_rust(reps, Path(td))
    if r_times is None:
        results["rust"] = {"median_ms": None, "min_ms": None, "reps": 0,
                           "ops_per_sec": None, "checksum": None,
                           "unavailable_reason": str(r_val)}
    else:
        results["rust"] = {**_stats(r_times), "checksum": r_val}
        checksums["rust"] = r_val
    unique = set(checksums.values())
    ranking = [name for name, _ in sorted(
        ((k, v["median_ms"]) for k, v in results.items() if v["median_ms"] is not None),
        key=lambda kv: kv[1])]
    return {
        "benchmark": "whisp_vs_py_vs_rust",
        "generated_at": __import__("datetime").datetime.now(__import__("datetime").timezone.utc).isoformat(),
        "hardware": {"platform": platform.platform(), "machine": platform.machine(),
                     "processor": platform.processor(), "cpu_count": __import__("os").cpu_count(),
                     "python": platform.python_version()},
        "workload": {"n": WORKLOAD_N, "modulus": MOD,
                     "definition": "sum(i*i for i in 1..N) % MOD",
                     "methodology": "whisper: parse+evaluate one generated arithmetic expression per rep; "
                                    "python: plain loop; rust: native compiled loop (rustc -O). "
                                    "Checksums must agree across legs."},
        "reps_per_leg": reps,
        "checksums_agree": len(unique) == 1,
        "checksum": next(iter(unique)) if len(unique) == 1 else None,
        "results": results,
        "ranking_fastest_first": ranking,
    }


def render_markdown(report: dict) -> str:
    lines = ["# Whisper vs Python vs Rust — honest benchmark", "",
             f"Workload: `{report['workload']['definition']}` · N={report['workload']['n']} · "
             f"reps/leg={report['reps_per_leg']} · checksums agree: {report['checksums_agree']}",
             "", "| leg | median ms | ops/sec | checksum |", "|---|---|---|---|"]
    for name in ("whisper", "python", "rust"):
        r = report["results"].get(name, {})
        if r.get("median_ms") is None:
            lines.append(f"| {name} | unavailable ({r.get('unavailable_reason', '?')}) | — | — |")
        else:
            lines.append(f"| {name} | {r['median_ms']:.4f} | {r['ops_per_sec']:.2f} | {r['checksum']} |")
    lines += ["", f"Fastest first: {', '.join(report['ranking_fastest_first']) or '(none ran)'}", ""]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Whisper vs Python vs Rust benchmark (honest report)")
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--out", default=None)
    args = ap.parse_args(list(sys.argv[1:] if argv is None else argv))
    report = run_benchmark(reps=max(1, args.reps))
    print(json.dumps(report, indent=2))
    print(render_markdown(report))
    if args.out:
        Path(args.out).write_text(json.dumps(report, indent=2), encoding="utf-8")
    if not report["checksums_agree"]:
        print("FAIL: checksum mismatch across legs", file=sys.stderr)
        return 1
    print("WHISP-154 PASS: cross-language checksums agree; timings published win or lose")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
