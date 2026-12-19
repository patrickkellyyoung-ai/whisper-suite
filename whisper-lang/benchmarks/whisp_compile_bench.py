"""Measure actual standalone frontend/CLI calls; not a native compiler claim."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import statistics
import sys
import time
from pathlib import Path
from typing import Callable

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from whisper_lang.cli.main import check_source, transpile
from whisper_lang.frontend.lexer import tokenize
from whisper_lang.frontend.parser import parse_program


def bounded_integer(value: int, name: str, minimum: int, maximum: int) -> int:
    if type(value) is not int or not minimum <= value <= maximum:
        raise ValueError(f"{name} must be an integer from {minimum} through {maximum}")
    return value


def sample_source(statements: int = 16) -> str:
    bounded_integer(statements, "statements", 1, 256)
    lines = [f"let value_{i} = {i} + {i + 1}" for i in range(statements)]
    lines += ["let total = " + " + ".join(f"value_{i}" for i in range(statements))]
    return "\n".join(lines) + "\n"


def measure(operation: Callable[[], object], repeats: int, warmup: int) -> tuple[dict, object]:
    for _ in range(warmup):
        operation()
    samples = []
    result = None
    for _ in range(repeats):
        start = time.perf_counter_ns()
        result = operation()
        samples.append(time.perf_counter_ns() - start)
    ordered = sorted(samples)
    return {
        "samples_ns": samples,
        "min_ns": ordered[0],
        "median_ns": statistics.median(samples),
        "mean_ns": statistics.fmean(samples),
        "p95_ns": ordered[math.ceil(len(ordered) * 0.95) - 1],
        "max_ns": ordered[-1],
    }, result


def benchmark(source: str, repeats: int = 10, warmup: int = 2) -> tuple[dict, str]:
    bounded_integer(repeats, "repeats", 1, 10000)
    bounded_integer(warmup, "warmup", 0, 1000)
    if not isinstance(source, str) or not source.strip():
        raise ValueError("source must be non-empty Whisper text")
    errors = check_source(source)
    if errors:
        raise ValueError("Compiler validation failed: " + "; ".join(errors))
    phases = {}
    phases["frontend_lexer"], tokens = measure(lambda: tokenize(source), repeats, warmup)
    phases["frontend_program_parser"], parsed = measure(lambda: parse_program(source), repeats, warmup)

    def checked():
        diagnostics = check_source(source)
        if diagnostics:
            raise ValueError("Compiler validation failed: " + "; ".join(diagnostics))
        return diagnostics

    phases["cli_check_inclusive"], _ = measure(checked, repeats, warmup)
    phases["cli_python_subset_emission"], generated = measure(lambda: transpile(source), repeats, warmup)
    if not isinstance(generated, str):
        raise TypeError("CLI emitter did not return source text")
    # The host syntax check is validation, not a measured native compilation phase.
    compile(generated, "<whisper-benchmark-artifact>", "exec")
    encoded = generated.encode("utf-8")
    report = {
        "schema": "whisper.compiler-benchmark/v1",
        "backend": "standalone CLI Python subset; NOT native compilation",
        "python": sys.version.split()[0],
        "clock": "perf_counter_ns",
        "repeats": repeats,
        "warmup": warmup,
        "timings_additive": False,
        "scope": "Independent API calls; CLI check includes lexing, expression parsing and subset evaluation. "
                 "No isolated typecheck/ownership/native/linker timings are claimed.",
        "source": {"bytes": len(source.encode("utf-8")), "sha256": hashlib.sha256(source.encode("utf-8")).hexdigest()},
        "outputs": {"tokens": len(tokens), "functions": len(parsed.functions),
                    "statements": len(parsed.statements),
                    "artifact_bytes": len(encoded), "artifact_sha256": hashlib.sha256(encoded).hexdigest()},
        "phases": phases,
    }
    return report, generated


def main(argv: list[str] | None = None) -> int:
    arguments = sys.argv[1:] if argv is None else argv
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path)
    parser.add_argument("--statements", type=int, default=16)
    parser.add_argument("--repeats", type=int, default=10)
    parser.add_argument("--warmup", type=int, default=2)
    args = parser.parse_args(arguments)
    source = args.source.read_text(encoding="utf-8") if args.source else sample_source(args.statements)
    report, _ = benchmark(source, args.repeats, args.warmup)
    print(json.dumps(report, indent=2))
    if not arguments:
        import pytest
        result = pytest.main([str(ROOT / "tests" / "test_whisp_151_compile_bench.py"), "-q", "-s"])
        if result:
            return int(result)
        print("WHISP-151 PASS: measured real compiler API calls and executable emitted artifact")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
