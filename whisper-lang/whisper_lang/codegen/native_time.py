"""WHISP-245: Native `.exe` `time` & monotonic stopwatch helpers."""
from __future__ import annotations

import shutil
import subprocess
from pathlib import Path


RUST_TIME_PRELUDE = """\
mod wh_time {
    use std::thread;
    use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

    pub struct Stopwatch {
        start: Instant,
    }

    impl Stopwatch {
        pub fn start_new() -> Self {
            Self { start: Instant::now() }
        }

        pub fn elapsed_ms(&self) -> f64 {
            self.start.elapsed().as_secs_f64() * 1000.0
        }
    }

    pub fn epoch_secs() -> f64 {
        SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_secs_f64())
            .unwrap_or(0.0)
    }

    pub fn sleep_ms(ms: u64) {
        thread::sleep(Duration::from_millis(ms));
    }
}
"""


def emit_rust_time_helpers() -> str:
    """Return zero-dependency Rust `std::time` helpers for native `.exe` codegen."""
    return RUST_TIME_PRELUDE


def compile_rust_with_time(main_body_rs: str, out_exe: Path) -> Path:
    rustc = shutil.which("rustc")
    if not rustc:
        raise RuntimeError("rustc not found on PATH")
    src_path = out_exe.with_suffix(".rs")
    src_path.write_text(f"{RUST_TIME_PRELUDE}\n{main_body_rs}\n", encoding="utf-8")
    proc = subprocess.run(
        [rustc, str(src_path), "-O", "-o", str(out_exe)],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"rustc failed: {proc.stderr}")
    return out_exe
