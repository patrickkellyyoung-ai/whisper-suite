"""Native .exe closures & higher-order functions codegen (WHISP-243).

Emits Rust closures (`|x| ...`), `.into_iter().map()`, `.filter()`, and
pipe (`|>`) chains natively, and compiles/runs them via `rustc`.
"""
from __future__ import annotations

import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import List, Sequence, Tuple


@dataclass
class PipeStage:
    """One stage in a Whisper `|>` pipeline."""

    op: str  # "map", "filter", "sum", "count", "call"
    params: Sequence[str] = ()
    body: str = ""
    fn_name: str = ""


def emit_closure(params: Sequence[str], body: str, move: bool = False) -> str:
    prefix = "move " if move else ""
    param_list = ", ".join(params)
    return f"{prefix}|{param_list}| {body}"


def emit_map(collection_expr: str, params: Sequence[str], body: str) -> str:
    closure = emit_closure(params, body)
    return f"({collection_expr}).into_iter().map({closure}).collect::<Vec<_>>()"


def emit_filter(collection_expr: str, params: Sequence[str], body: str) -> str:
    closure = emit_closure(params, body)
    return f"({collection_expr}).into_iter().filter({closure}).collect::<Vec<_>>()"


def emit_pipe_chain(initial_expr: str, stages: Sequence[PipeStage]) -> str:
    """Lower a Whisper `|>` pipe chain into native Rust iterator/closure expressions."""
    expr = initial_expr
    in_iter = False

    for stage in stages:
        if stage.op == "map":
            if not in_iter:
                expr = f"({expr}).into_iter()"
                in_iter = True
            expr = f"{expr}.map({emit_closure(stage.params, stage.body)})"
        elif stage.op == "filter":
            if not in_iter:
                expr = f"({expr}).into_iter()"
                in_iter = True
            expr = f"{expr}.filter({emit_closure(stage.params, stage.body)})"
        elif stage.op == "sum":
            if not in_iter:
                expr = f"({expr}).into_iter()"
            expr = f"{expr}.sum::<i64>()"
            in_iter = False
        elif stage.op == "count":
            if not in_iter:
                expr = f"({expr}).into_iter()"
            expr = f"{expr}.count()"
            in_iter = False
        elif stage.op == "call":
            if in_iter:
                expr = f"{expr}.collect::<Vec<_>>()"
                in_iter = False
            expr = f"{stage.fn_name}({expr})"
        else:
            raise ValueError(f"Unsupported pipe stage op: {stage.op}")

    if in_iter:
        expr = f"{expr}.collect::<Vec<_>>()"
    return expr


def compile_and_run_rust(rust_source: str, work_dir: Path) -> Tuple[int, str]:
    """Compile `rust_source` to a native `.exe` with `rustc` and execute it."""
    src_path = work_dir / "main.rs"
    exe_path = work_dir / "main.exe"
    src_path.write_text(rust_source, encoding="utf-8")

    comp = subprocess.run(
        ["rustc", str(src_path), "-O", "-o", str(exe_path)],
        capture_output=True,
        text=True,
        timeout=30,
    )
    if comp.returncode != 0:
        raise RuntimeError(f"rustc failed:\n{comp.stderr}")

    run = subprocess.run(
        [str(exe_path)],
        capture_output=True,
        text=True,
        timeout=15,
    )
    return run.returncode, run.stdout


def main() -> int:
    pipe_expr = emit_pipe_chain(
        "vec![1i64, -2, 3, 4, -5]",
        [
            PipeStage(op="filter", params=["x"], body="*x > 0"),
            PipeStage(op="map", params=["x"], body="x * 10"),
            PipeStage(op="sum"),
        ],
    )
    closure_expr = emit_closure(["a: i64", "b: i64"], "a + b")
    rust_src = (
        "fn main() {\n"
        f"    let add = {closure_expr};\n"
        f"    let total: i64 = {pipe_expr};\n"
        "    println!(\"{},{}\", add(2, 3), total);\n"
        "}\n"
    )
    with tempfile.TemporaryDirectory() as tmp:
        rc, out = compile_and_run_rust(rust_src, Path(tmp))
    assert rc == 0 and out.strip() == "5,80", f"Unexpected output: {out!r}"
    print(f"Native exe output: {out.strip()}")
    print("WHISP-243 NATIVE CLOSURES PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
