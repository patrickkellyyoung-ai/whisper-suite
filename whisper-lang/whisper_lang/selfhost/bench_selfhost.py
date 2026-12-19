"""Benchmark Stage-1 Python bootstrap against its generated Stage-2 compiler."""
from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path
from typing import Sequence

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from whisper_lang.selfhost.bootstrap_stage2 import (
    BootError, compile_program as stage1_compile, stage2_compiler_source,
)

PASS_TOKEN = "WHISP2_076_SELFHOST_BENCH_PASS"
BENCH_SOURCE = """# repeated constant folding workload
let a = 17
let b = 25
let c = a * b
let three = 3
let d = c + three
print(d)
"""


def build_stage2():
    namespace: dict[str, object] = {}
    exec(compile(stage2_compiler_source(), "<whc-stage2>", "exec"), namespace)
    return namespace["compile_program"]


def _timed(compiler, source: str, iterations: int) -> tuple[float, str]:
    outputs = []
    start = time.perf_counter()
    for _ in range(iterations):
        outputs.append(compiler(source))
    elapsed = time.perf_counter() - start
    if any(out != outputs[0] for out in outputs[1:]):
        raise AssertionError("compiler output changed between identical source runs")
    return elapsed, outputs[0]


def benchmark(iterations: int = 1000, repeats: int = 5, source: str = BENCH_SOURCE) -> dict[str, object]:
    if iterations < 1 or repeats < 1:
        raise ValueError("iterations and repeats must be positive")
    if not isinstance(source, str) or not source.strip():
        raise ValueError("source must be a non-empty string")
    stage2_compile = build_stage2()
    stage1_samples, stage2_samples = [], []
    expected = stage1_compile(source)
    for _ in range(repeats):
        elapsed1, output1 = _timed(stage1_compile, source, iterations)
        elapsed2, output2 = _timed(stage2_compile, source, iterations)
        if output1 != expected or output2 != expected:
            raise AssertionError("Stage-1/Stage-2 fixed-point output mismatch")
        stage1_samples.append(elapsed1)
        stage2_samples.append(elapsed2)
    stage1_median = statistics.median(stage1_samples)
    stage2_median = statistics.median(stage2_samples)
    return {"iterations_per_repeat": iterations, "repeats": repeats,
            "source_lines": len(source.splitlines()), "source_bytes": len(source.encode("utf-8")),
            "stage1_compiles_per_second": iterations / stage1_median,
            "stage2_compiles_per_second": iterations / stage2_median,
            "stage2_over_stage1_speedup": stage1_median / stage2_median,
            "stage1_median_seconds": stage1_median,
            "stage2_median_seconds": stage2_median,
            "fixed_point": True, "output_sha256": __import__("hashlib").sha256(expected.encode()).hexdigest()}


def _self_test() -> None:
    report = benchmark(iterations=10, repeats=2)
    assert report["fixed_point"] and report["stage1_compiles_per_second"] > 0
    assert report["stage2_compiles_per_second"] > 0
    stage2 = build_stage2()
    for source in ("", "   \n# empty\n", "print(missing)\n"):
        for compiler in (stage1_compile, stage2):
            try:
                compiler(source)
            except (BootError, ValueError):
                pass
            else:
                raise AssertionError(f"invalid source accepted: {source!r}")
    for kwargs in ({"iterations": 0}, {"repeats": 0}, {"source": "  "}):
        try:
            benchmark(**kwargs)
        except ValueError:
            pass
        else:
            raise AssertionError(f"invalid benchmark configuration accepted: {kwargs}")
    print(PASS_TOKEN)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--iterations", type=int, default=1000)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--token", default=PASS_TOKEN)
    args = parser.parse_args(argv)
    if args.self_test:
        _self_test()
    else:
        print("SELFHOST_BENCH_RESULT", json.dumps(benchmark(args.iterations, args.repeats), sort_keys=True))
        print(args.token)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
