"""ATLAS-326 acceptance smoke: run the real IQ4_NL cargo tests.

The deliverable is a Rust kernel, so the acceptance command from the ticket
(`cargo test quant::iq4_nl`) is executed here as a subprocess. Passes only if
cargo exits 0, all six kernel tests are reported as `ok`, and no test failed.

Prints `ATLAS-326 PASS` on success.
"""

from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CRATE = ROOT / "atlas_core"
EXPECTED_TESTS = 6


def main() -> int:
    if not (CRATE / "Cargo.toml").is_file():
        print(f"FAIL: crate not found at {CRATE}")
        return 1

    mod_rs = CRATE / "src" / "quant" / "mod.rs"
    if "pub mod iq4_nl;" not in mod_rs.read_text(encoding="utf-8"):
        print("FAIL: iq4_nl module is not registered in quant/mod.rs")
        return 1

    proc = subprocess.run(
        ["cargo", "test", "quant::iq4_nl"],
        cwd=str(CRATE),
        capture_output=True,
        text=True,
    )
    out = proc.stdout + proc.stderr
    tail = "\n".join(out.strip().splitlines()[-12:])
    print("--- cargo test quant::iq4_nl ---")
    print(tail)
    print("--- end cargo output ---")

    if proc.returncode != 0:
        print(f"FAIL: cargo test exited {proc.returncode}")
        return 1

    passed = re.findall(r"test quant::iq4_nl::tests::(\w+) \.\.\. ok", out)
    if len(passed) != EXPECTED_TESTS:
        print(f"FAIL: expected {EXPECTED_TESTS} passing tests, saw {len(passed)}: {passed}")
        return 1
    if "FAILED" in out or "test result: FAILED" in out:
        print("FAIL: cargo output contains a failure")
        return 1
    if f"test result: ok. {EXPECTED_TESTS} passed; 0 failed" not in out:
        print("FAIL: lib test summary line missing or unexpected")
        return 1

    print(f"verified tests: {', '.join(sorted(passed))}")
    print("ATLAS-326 PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
