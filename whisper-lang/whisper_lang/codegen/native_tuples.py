"""WHISP-261: Native `.exe` `tuple` & destructuring codegen."""
from __future__ import annotations

import shutil
import subprocess
from pathlib import Path


def emit_tuple_expr(elements: list[str]) -> str:
    """Emit a Rust tuple expression like `(a, b, c)`."""
    if len(elements) == 1:
        return f"({elements[0]},)"
    return f"({', '.join(elements)})"


def emit_tuple_destructure(names: list[str], expr: str, mutable: bool = False) -> str:
    """Emit a Rust `let (a, b) = expr;` or `let (mut a, mut b) = expr;` binding."""
    kw = "mut " if mutable else ""
    pat = ", ".join(f"{kw}{n}" for n in names)
    return f"let ({pat}) = {expr};"


def compile_rust_tuples(rust_code: str, out_exe: Path) -> Path:
    rustc = shutil.which("rustc")
    if not rustc:
        raise RuntimeError("rustc not found on PATH")
    src_path = out_exe.with_suffix(".rs")
    src_path.write_text(rust_code, encoding="utf-8")
    proc = subprocess.run(
        [rustc, str(src_path), "-O", "-o", str(out_exe)],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"rustc failed: {proc.stderr}")
    return out_exe
