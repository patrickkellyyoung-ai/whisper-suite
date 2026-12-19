"""WHISP-238: Native `.exe` file I/O (`fs.read_text`, `fs.write_text`, `fs.exists`)."""
from __future__ import annotations

import shutil
import subprocess
from pathlib import Path


RUST_FS_PRELUDE = """\
mod wh_fs {
    use std::fs;
    use std::path::Path;

    pub fn exists(path: &str) -> bool {
        Path::new(path).exists()
    }

    pub fn read_text(path: &str) -> Result<String, String> {
        fs::read_to_string(path).map_err(|e| format!("fs.read_text({}): {}", path, e))
    }

    pub fn write_text(path: &str, content: &str) -> Result<(), String> {
        fs::write(path, content).map_err(|e| format!("fs.write_text({}): {}", path, e))
    }
}
"""


def emit_rust_fs_helpers() -> str:
    """Return zero-dependency Rust `std::fs` runtime helpers for native `.exe` codegen."""
    return RUST_FS_PRELUDE


def compile_rust_with_fs(main_body_rs: str, out_exe: Path) -> Path:
    """Compile a Rust program using `wh_fs` helpers into a native `.exe` if `rustc` is installed."""
    rustc = shutil.which("rustc")
    if not rustc:
        raise RuntimeError("rustc not found on PATH")
    src_path = out_exe.with_suffix(".rs")
    src_path.write_text(f"{RUST_FS_PRELUDE}\n{main_body_rs}\n", encoding="utf-8")
    proc = subprocess.run(
        [rustc, str(src_path), "-O", "-o", str(out_exe)],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"rustc failed: {proc.stderr}")
    return out_exe
