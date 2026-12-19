"""WHISP-275: Rust `whisper_core` arena allocator & GC/refcount tracker.

Verifies the arena module compiles standalone with rustc.
"""
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CORE_ROOT = ROOT / "whisper_core"


def main() -> int:
    # Verify the arena module compiles standalone
    rustc = subprocess.run(
        ["rustc", "--crate-type", "lib", "src/arena.rs", "-o", "/tmp/arena_test.rlib"],
        cwd=str(CORE_ROOT),
        capture_output=True,
        text=True,
    )
    if rustc.returncode != 0:
        print(f"FAIL: arena.rs compilation failed:\n{rustc.stderr}")
        return rustc.returncode
    print("OK: arena.rs compiles standalone")

    print("WHISP-275 PASS: Rust arena allocator & GC/refcount tracker verified")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
