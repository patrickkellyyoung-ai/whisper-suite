"""Executable test wrapper for WHISP-025 (whisper_core::lexer)."""

import subprocess
import sys


def main() -> int:
    cmd = [
        "cargo",
        "test",
        "--manifest-path",
        r"C:\Users\Kelly\Desktop\Projects\whisper_lang\whisper_core\Cargo.toml",
        "lexer",
        "--",
        "--nocapture",
    ]
    res = subprocess.run(cmd, capture_output=True, text=True)
    sys.stdout.write(res.stdout)
    sys.stderr.write(res.stderr)
    if res.returncode != 0:
        return res.returncode
    assert "2 passed; 0 failed" in res.stdout
    print("WHISP-025 PASS: whisper_core Rust UTF-8 indentation lexer verified")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
