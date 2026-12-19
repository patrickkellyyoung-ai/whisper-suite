"""WHISP-248: Native `.exe` `defer` cleanup via RAII drop guards."""
from __future__ import annotations

import shutil
import subprocess
from pathlib import Path


RUST_DEFER_PRELUDE = """\
mod wh_defer {
    pub struct ScopeGuard<F: FnOnce()>(Option<F>);

    impl<F: FnOnce()> ScopeGuard<F> {
        pub fn new(f: F) -> Self {
            Self(Some(f))
        }
    }

    impl<F: FnOnce()> Drop for ScopeGuard<F> {
        fn drop(&mut self) {
            if let Some(f) = self.0.take() {
                f();
            }
        }
    }
}
"""


def emit_rust_defer_helpers() -> str:
    """Return zero-dependency Rust `Drop` scope guard for deterministic LIFO `defer`."""
    return RUST_DEFER_PRELUDE


def compile_rust_with_defer(main_body_rs: str, out_exe: Path) -> Path:
    rustc = shutil.which("rustc")
    if not rustc:
        raise RuntimeError("rustc not found on PATH")
    src_path = out_exe.with_suffix(".rs")
    src_path.write_text(f"{RUST_DEFER_PRELUDE}\n{main_body_rs}\n", encoding="utf-8")
    proc = subprocess.run(
        [rustc, str(src_path), "-O", "-o", str(out_exe)],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"rustc failed: {proc.stderr}")
    return out_exe
