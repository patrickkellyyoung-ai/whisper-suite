"""ATLAS-330: Rust IQ2_S (82B/256) super-block dequantizer unit test.

Runs the real cargo test for quant::iq2_s and asserts 3 tests pass.
"""

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ATLAS_CORE = ROOT / "atlas_core"


def main() -> int:
    r = subprocess.run(
        ["cargo", "test", "--lib", "quant::iq2_s", "--", "--nocapture"],
        cwd=str(ATLAS_CORE),
        capture_output=True,
        text=True,
    )
    sys.stdout.write(r.stdout)
    sys.stderr.write(r.stderr)
    if r.returncode != 0:
        return r.returncode
    # Confirm the 3 iq2_s tests actually ran and passed
    out = r.stdout + r.stderr
    assert "3 passed" in out, f"Expected 3 passed, got:\n{out}"
    assert "test_iq2_s_matches_reference_256" in out
    assert "test_iq2_s_dequantize_slice" in out
    assert "rejects_bad_length" in out
    print("ATLAS-330 PASS: iq2_s Rust unit tests (3 passed) verified via cargo test.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
