"""WHISP-257: Native `.exe` subprocess runner (`process.run`)."""
from __future__ import annotations

import shutil
import subprocess
from pathlib import Path


RUST_PROCESS_PRELUDE = """\
mod wh_process {
    use std::process::Command;

    #[derive(Debug, Clone)]
    pub struct RunOutput {
        pub status: i32,
        pub stdout: String,
        pub stderr: String,
    }

    pub fn run(program: &str, args: &[&str]) -> Result<RunOutput, String> {
        let out = Command::new(program)
            .args(args)
            .output()
            .map_err(|e| format!("process.run({}): {}", program, e))?;
        Ok(RunOutput {
            status: out.status.code().unwrap_or(-1),
            stdout: String::from_utf8_lossy(&out.stdout).into_owned(),
            stderr: String::from_utf8_lossy(&out.stderr).into_owned(),
        })
    }
}
"""


def emit_rust_process_helpers() -> str:
    """Return zero-dependency Rust `std::process::Command` wrapper."""
    return RUST_PROCESS_PRELUDE


def compile_rust_with_process(main_body_rs: str, out_exe: Path) -> Path:
    rustc = shutil.which("rustc")
    if not rustc:
        raise RuntimeError("rustc not found on PATH")
    src_path = out_exe.with_suffix(".rs")
    src_path.write_text(f"{RUST_PROCESS_PRELUDE}\n{main_body_rs}\n", encoding="utf-8")
    proc = subprocess.run(
        [rustc, str(src_path), "-O", "-o", str(out_exe)],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"rustc failed: {proc.stderr}")
    return out_exe
