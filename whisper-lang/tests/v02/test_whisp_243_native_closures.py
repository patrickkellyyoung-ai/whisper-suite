"""Tests for native .exe closures & higher-order functions (WHISP-243)."""
from __future__ import annotations

import shutil
import sys
from pathlib import Path

import pytest

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from whisper_lang.codegen.native_closures import (
    PipeStage,
    compile_and_run_rust,
    emit_closure,
    emit_filter,
    emit_map,
    emit_pipe_chain,
)


@pytest.mark.skipif(shutil.which("rustc") is None, reason="rustc required")
def test_compiles_and_runs_closure_and_pipe_pipelines_in_exe(tmp_path: Path) -> None:
    mapped = emit_map("vec![1i64, 2, 3]", ["x"], "x + 1")
    filtered = emit_filter("vec![1i64, 2, 3, 4]", ["x"], "*x % 2 == 0")
    piped = emit_pipe_chain(
        "vec![1i64, 2, 3, 4, 5]",
        [
            PipeStage(op="filter", params=["x"], body="*x >= 3"),
            PipeStage(op="map", params=["x"], body="x * x"),
            PipeStage(op="sum"),
        ],
    )
    fn_cls = emit_closure(["k: i64"], "k * 3", move=True)

    rust_src = (
        "fn main() {\n"
        f"    let m = {mapped};\n"
        f"    let f = {filtered};\n"
        f"    let p: i64 = {piped};\n"
        f"    let triple = {fn_cls};\n"
        '    println!("{:?}|{:?}|{}|{}", m, f, p, triple(7));\n'
        "}\n"
    )
    rc, out = compile_and_run_rust(rust_src, tmp_path)
    assert rc == 0
    assert out.strip() == "[2, 3, 4]|[2, 4]|50|21"
