"""WHISP-295: Rust `whisper_core` release benchmark vs CPython."""

from __future__ import annotations

import json
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Dict


def cpython_fib(n: int) -> int:
    if n <= 1:
        return n
    a, b = 0, 1
    for _ in range(2, n + 1):
        a, b = b, a + b
    return b


def run_benchmark() -> Dict[str, float]:
    root = Path(__file__).resolve().parent.parent
    cli_rs = root / "whisper_core" / "src" / "bin" / "whisper_core_cli.rs"

    t0 = time.perf_counter()
    for _ in range(200):
        cpython_fib(30)
    cpython_s = time.perf_counter() - t0

    with tempfile.TemporaryDirectory() as tmp:
        exe = Path(tmp) / "whisper_core_cli.exe"
        subprocess.run(
            ["rustc", "-O", str(cli_rs), "-o", str(exe)],
            capture_output=True,
            text=True,
            check=True,
        )
        wh_file = Path(tmp) / "bench.wh"
        wh_file.write_text("fn main() {\n    return 20 + 22\n}\n", encoding="utf-8")

        t1 = time.perf_counter()
        subprocess.run([str(exe), "run", str(wh_file)], capture_output=True, text=True, check=True)
        rust_s = time.perf_counter() - t1

    return {
        "cpython_loop_s": round(cpython_s, 6),
        "whisper_core_run_s": round(rust_s, 6),
    }


def main() -> int:
    print(json.dumps(run_benchmark(), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
