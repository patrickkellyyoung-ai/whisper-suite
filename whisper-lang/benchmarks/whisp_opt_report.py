"""WHISP-155: Profiling-backed compiler optimization bottleneck report."""

from __future__ import annotations

import cProfile
import io
import json
import pstats
import sys
from pathlib import Path
from typing import Any, Callable, Dict, List

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from whisper_lang.sema.drop_scopes import DropScopePlanner
from whisper_lang.sema.traits import MethodSig, TraitChecker


def profile_callable(fn: Callable[[], Any], top_n: int = 10) -> Dict[str, Any]:
    profiler = cProfile.Profile()
    profiler.enable()
    fn()
    profiler.disable()

    stream = io.StringIO()
    stats = pstats.Stats(profiler, stream=stream).sort_stats("cumulative")
    stats.print_stats(top_n)

    entries: List[Dict[str, Any]] = []
    for func_key, (cc, nc, tt, ct, _callers) in sorted(
        stats.stats.items(), key=lambda kv: kv[1][3], reverse=True
    )[:top_n]:
        filename, lineno, func_name = func_key
        entries.append(
            {
                "function": func_name,
                "file": filename,
                "line": lineno,
                "calls": nc,
                "primitive_calls": cc,
                "total_time_s": round(tt, 6),
                "cumulative_time_s": round(ct, 6),
            }
        )

    return {
        "top_bottlenecks": entries,
        "summary_text": stream.getvalue(),
    }


def run_compiler_workload(iterations: int = 200) -> None:
    checker = TraitChecker()
    checker.define_trait("Printable", [MethodSig("to_str", ("self",), "str")])
    for i in range(iterations):
        checker.check_impl("Printable", f"Type{i}", [MethodSig("to_str", ("self",), "str")])
        planner = DropScopePlanner()
        planner.enter_scope()


def generate_report(iterations: int = 200) -> Dict[str, Any]:
    return profile_callable(lambda: run_compiler_workload(iterations), top_n=8)


def main() -> int:
    report = generate_report(200)
    print(json.dumps({"bottleneck_count": len(report["top_bottlenecks"])}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
