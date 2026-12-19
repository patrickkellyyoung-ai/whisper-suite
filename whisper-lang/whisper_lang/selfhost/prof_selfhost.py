"""Profile peak and retained memory for Whisper bootstrap compiler stages."""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import sys
import time
import tracemalloc
from pathlib import Path
from typing import Callable, Sequence

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from whisper_lang.selfhost.bootstrap_stage2 import compile_program as stage1_compile
from whisper_lang.selfhost.bench_selfhost import build_stage2

PASS_TOKEN = "WHISP2_077_MEMORY_PROFILE_PASS"


def workload(lines: int = 250) -> str:
    if not 1 <= lines <= 50_000:
        raise ValueError("lines must be in [1, 50000]")
    out = ["# generated compile-memory workload"]
    for i in range(lines):
        out.append(f"let value_{i} = {i}")
    out.append(f"print(value_{lines - 1})")
    return "\n".join(out) + "\n"


def profile_compiler(compiler: Callable[[str], str], source: str,
                     iterations: int = 20) -> dict[str, int | float | str]:
    if not isinstance(source, str) or not source.strip():
        raise ValueError("source must be non-empty")
    if iterations < 1:
        raise ValueError("iterations must be positive")
    gc.collect()
    tracemalloc.start()
    baseline_current, _ = tracemalloc.get_traced_memory()
    started = time.perf_counter()
    digest = hashlib.sha256()
    for _ in range(iterations):
        result = compiler(source)
        digest.update(result.encode("utf-8"))
        del result
    elapsed = time.perf_counter() - started
    current, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    return {"iterations": iterations, "source_bytes": len(source.encode("utf-8")),
            "retained_growth_bytes": max(0, current - baseline_current),
            "peak_additional_bytes": max(0, peak - baseline_current),
            "compiles_per_second": iterations / max(elapsed, 1e-12),
            "elapsed_seconds": elapsed, "output_digest": digest.hexdigest()}


def run_profile(lines: int = 250, iterations: int = 20) -> dict[str, object]:
    source = workload(lines)
    stage2_compile = build_stage2()
    stage1 = profile_compiler(stage1_compile, source, iterations)
    stage2 = profile_compiler(stage2_compile, source, iterations)
    if stage1["output_digest"] != stage2["output_digest"]:
        raise AssertionError("Stage-1 and Stage-2 compiler outputs differ")
    return {"source_lines": len(source.splitlines()), "stage1": stage1, "stage2": stage2,
            "fixed_point": True}


def _self_test() -> None:
    small = workload(5)
    stage2 = build_stage2()
    a = profile_compiler(stage1_compile, small, 2)
    b = profile_compiler(stage2, small, 2)
    assert a["output_digest"] == b["output_digest"]
    assert a["peak_additional_bytes"] >= 0 and b["retained_growth_bytes"] >= 0
    for kwargs in ({"lines": 0}, {"lines": 50_001}, {"iterations": 0}):
        try:
            run_profile(**kwargs)
        except ValueError:
            pass
        else:
            raise AssertionError(f"invalid profiler input accepted: {kwargs}")
    for args in ((lambda _: "", " ", 1), (lambda _: "", "ok", 0)):
        try:
            profile_compiler(*args)
        except ValueError:
            pass
        else:
            raise AssertionError("invalid profile arguments accepted")
    print(PASS_TOKEN)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lines", type=int, default=250)
    parser.add_argument("--iterations", type=int, default=20)
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--token", default=PASS_TOKEN)
    args = parser.parse_args(argv)
    if args.self_test:
        _self_test()
    else:
        print("SELFHOST_MEMORY_PROFILE", json.dumps(run_profile(args.lines, args.iterations), sort_keys=True))
        print(args.token)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
