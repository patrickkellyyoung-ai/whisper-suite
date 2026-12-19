"""WHISP-259: Native `.exe` generic monomorphization."""
from __future__ import annotations

import shutil
import subprocess
from pathlib import Path


def emit_generic_fn(name: str, type_params: list[str], params: list[tuple[str, str]], ret_type: str, body: str) -> str:
    """Emit a Rust generic `<T, ...>` function from Whisper generic declaration."""
    tparams = ", ".join(type_params)
    plist = ", ".join(f"{pname}: {ptype}" for pname, ptype in params)
    return f"pub fn {name}<{tparams}>({plist}) -> {ret_type} {{\n    {body}\n}}"


def emit_generic_struct(name: str, type_params: list[str], fields: list[tuple[str, str]]) -> str:
    """Emit a Rust generic `<T, ...>` struct from Whisper generic declaration."""
    tparams = ", ".join(type_params)
    flist = "\n".join(f"    pub {fname}: {ftype}," for fname, ftype in fields)
    return f"#[derive(Debug, Clone, PartialEq)]\npub struct {name}<{tparams}> {{\n{flist}\n}}"


def compile_rust_generics(rust_code: str, out_exe: Path) -> Path:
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
