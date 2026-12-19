"""WHISP-276: Rust whisper_core List & HashMap native ops acceptance test.

Runs cargo test for collections module.
"""

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
WHISPER_CORE = ROOT / "whisper_core"


def main() -> int:
    r = subprocess.run(
        ["cargo", "test", "collections", "--", "--nocapture"],
        cwd=str(WHISPER_CORE),
        capture_output=True,
        text=True,
    )
    sys.stdout.write(r.stdout)
    sys.stderr.write(r.stderr)
    if r.returncode != 0:
        return r.returncode
    out = r.stdout + r.stderr
    assert "5 passed" in out, f"Expected 5 passed, got:\n{out}"
    assert "test_list_basic" in out
    assert "test_map_basic" in out
    print("WHISP-276 PASS: collections Rust unit tests (5 passed) verified via cargo test.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
