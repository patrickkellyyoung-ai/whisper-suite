"""WHISP-423: PyImport startup latency benchmark (<25ms overhead).

Measures, in fresh subprocesses (true cold-start cost), the median
wall time of:

* ``baseline``       — bare ``python -c pass``
* ``bridge_import``  — importing the PyImportBridge module tree
* ``eager_pyimport`` — bridge + eager ``pyimport json``
* ``lazy_pyimport``  — bridge + WHISP-415 lazy proxy creation (no use)

Overhead is each leg minus the baseline median. The budget asserted
by the acceptance test: lazy and bridge-import overheads stay under
25ms (eager is reported for comparison, not gated — importing json
eagerly is legitimately not free). In-process legs additionally time
proxy creation directly. Run: ``python benchmarks/pyimport_overhead_bench.py``.
"""
from __future__ import annotations

import argparse
import json
import statistics
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BUDGET_MS = 25.0

_LEGS = {
    "baseline": "pass",
    "bridge_import": "import whisper_lang.runtime.pyimport",
    "eager_pyimport": (
        "from whisper_lang.runtime.pyimport import PyImportBridge\n"
        "PyImportBridge().pyimport('json')\n"
    ),
    "lazy_pyimport": (
        "from whisper_lang.runtime.py_lazy import lazy_pyimport\n"
        "lazy_pyimport('json')\n"
    ),
}


def _time_subprocess(code: str, reps: int) -> list[float]:
    # One untimed warmup rep per leg (OS file cache / .pyc generation),
    # then `reps` timed reps. Disclosed in the report methodology.
    subprocess.run([sys.executable, "-c", code], cwd=str(ROOT),
                   capture_output=True, text=True, timeout=120,
                   stdin=subprocess.DEVNULL)
    times = []
    for _ in range(reps):
        start = time.perf_counter()
        proc = subprocess.run(
            [sys.executable, "-c", code], cwd=str(ROOT),
            capture_output=True, text=True, timeout=120,
            stdin=subprocess.DEVNULL)
        times.append((time.perf_counter() - start) * 1000.0)
        if proc.returncode != 0:
            raise RuntimeError(f"benchmark leg failed:\n{proc.stderr[-800:]}")
    return times


def _proxy_creation_ms(reps: int = 200) -> float:
    sys.path.insert(0, str(ROOT))
    from whisper_lang.runtime.py_lazy import lazy_pyimport
    start = time.perf_counter()
    for _ in range(reps):
        lazy_pyimport("json")
    return (time.perf_counter() - start) * 1000.0 / reps


def run_benchmark(reps: int = 5) -> dict:
    legs = {}
    medians = {}
    for name, code in _LEGS.items():
        times = _time_subprocess(code, reps)
        medians[name] = statistics.median(times)
        legs[name] = {
            "median_ms": round(medians[name], 2),
            "min_ms": round(min(times), 2),
            "overhead_vs_baseline_ms": None,
            "reps": reps,
        }
    for name in legs:
        legs[name]["overhead_vs_baseline_ms"] = round(
            medians[name] - medians["baseline"], 2)
    proxy_ms = _proxy_creation_ms()
    within_budget = (
        legs["bridge_import"]["overhead_vs_baseline_ms"] < BUDGET_MS
        and legs["lazy_pyimport"]["overhead_vs_baseline_ms"] < BUDGET_MS
        and proxy_ms < BUDGET_MS
    )
    return {
        "benchmark": "pyimport_startup_overhead",
        "budget_ms": BUDGET_MS,
        "reps_per_leg": reps,
        "legs": legs,
        "lazy_proxy_creation_ms_per_proxy": round(proxy_ms, 4),
        "within_budget": within_budget,
        "methodology": (
            "fresh subprocess per rep (cold interpreter), one untimed warmup rep "
            "per leg discarded; overhead = leg median minus bare-python median; "
            "proxy creation timed in-process over 200 calls"),
    }


def render_markdown(report: dict) -> str:
    lines = [
        "# PyImport startup overhead",
        "",
        f"Budget: <{report['budget_ms']:.0f} ms overhead · "
        f"within budget: {report['within_budget']}",
        "",
        "| leg | median ms | overhead vs baseline ms |",
        "|---|---|---|",
    ]
    for name, leg in report["legs"].items():
        overhead = leg["overhead_vs_baseline_ms"]
        lines.append(f"| {name} | {leg['median_ms']:.2f} | {overhead:.2f} |")
    lines.append(f"\nlazy proxy creation: {report['lazy_proxy_creation_ms_per_proxy']:.4f} ms/proxy")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reps", type=int, default=5)
    parser.add_argument("--out", default=None)
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(list(sys.argv[1:] if argv is None else argv))
    report = run_benchmark(reps=max(1, args.reps))
    if args.json:
        print(json.dumps(report, indent=2))
    else:
        print(render_markdown(report))
    if args.out:
        Path(args.out).write_text(json.dumps(report, indent=2), encoding="utf-8")
    if not report["within_budget"]:
        print("FAIL: pyimport overhead exceeds the 25ms budget", file=sys.stderr)
        return 1
    print("WHISP-423 PASS: pyimport startup overhead within 25ms budget")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
