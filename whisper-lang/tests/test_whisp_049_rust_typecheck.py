"""Executable test wrapper for WHISP-049 (whisper_core::typecheck)."""

import subprocess
import sys


def main() -> int:
    cmd = [
        "cargo",
        "test",
        "--manifest-path",
        r"C:\Users\Kelly\Desktop\Projects\whisper_lang\whisper_core\Cargo.toml",
        "typecheck",
        "--",
        "--nocapture",
    ]
    res = subprocess.run(cmd, capture_output=True, text=True)
    sys.stdout.write(res.stdout)
    sys.stderr.write(res.stderr)
    if res.returncode != 0:
        return res.returncode
    assert "1 passed; 0 failed" in res.stdout
    print("WHISP-049 PASS: whisper_core::typecheck positive & negative fixtures passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
