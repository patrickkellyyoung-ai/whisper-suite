"""WHISP-070: Compiler & native runtime benchmark suite."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any, Dict

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from whisper_lang.codegen.native_cfg import NativeCfgCodegen
from whisper_lang.frontend.parser import parse_program
from whisper_lang.ir.lower_cfg import CfgLowerer
from whisper_lang.sema.pipeline import check_project
from whisper_lang.vm.interpreter import run_source

SAMPLE_WH = """
fn add(a: int, b: int) -> int:
    return a + b

fn main() -> int:
    var x = 10
    x += add(5, 7)
    return x
"""


def run_benchmark(iters: int = 20) -> Dict[str, Any]:
    t0 = time.perf_counter()
    for _ in range(iters):
        _ = parse_program(SAMPLE_WH)
    parse_ms = ((time.perf_counter() - t0) / iters) * 1000.0

    t1 = time.perf_counter()
    for _ in range(iters):
        _ = check_project({"bench.wh": SAMPLE_WH})
    sema_ms = ((time.perf_counter() - t1) / iters) * 1000.0

    low = CfgLowerer()
    cg = NativeCfgCodegen()
    t2 = time.perf_counter()
    c_code = ""
    for _ in range(iters):
        c_code = cg.emit_cfg("bench_fn", low.lower_while("i < 10", ["i += 1"]))
    codegen_ms = ((time.perf_counter() - t2) / iters) * 1000.0

    t3 = time.perf_counter()
    vm_out = 0
    for _ in range(iters):
        vm_out = run_source(SAMPLE_WH, "main")
    vm_ms = ((time.perf_counter() - t3) / iters) * 1000.0

    return {
        "iters": iters,
        "parse_ms": round(parse_ms, 4),
        "sema_ms": round(sema_ms, 4),
        "codegen_ms": round(codegen_ms, 4),
        "vm_ms": round(vm_ms, 4),
        "c_code_bytes": len(c_code.encode("utf-8")),
        "vm_result": vm_out,
    }


if __name__ == "__main__":
    print(json.dumps(run_benchmark(), indent=2))
