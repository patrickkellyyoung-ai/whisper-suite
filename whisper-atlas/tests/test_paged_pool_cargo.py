"""ATLAS-412 acceptance smoke: run the real paged-pool cargo tests.

The ticket's acceptance command is `cargo test kv::paged_pool`, which includes
the concurrent alloc/share/evict stress tests. Passes only if cargo exits 0,
all eight pool tests are reported `ok`, and no failure appears.

Prints `ATLAS-412 PASS` on success.
"""

from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CRATE = ROOT / "atlas_core"
EXPECTED_TESTS = 8


def main() -> int:
    if not (CRATE / "Cargo.toml").is_file():
        print(f"FAIL: crate not found at {CRATE}")
        return 1

    lib_rs = CRATE / "src" / "lib.rs"
    if "pub mod kv;" not in lib_rs.read_text(encoding="utf-8"):
        print("FAIL: kv module is not registered in lib.rs")
        return 1

    proc = subprocess.run(
        ["cargo", "test", "kv::paged_pool"],
        cwd=str(CRATE),
        capture_output=True,
        text=True,
    )
    out = proc.stdout + proc.stderr
    print("--- cargo test kv::paged_pool ---")
    print("\n".join(out.strip().splitlines()[-12:]))
    print("--- end cargo output ---")

    if proc.returncode != 0:
        print(f"FAIL: cargo test exited {proc.returncode}")
        return 1

    passed = re.findall(r"test kv::paged_pool::tests::(\w+) \.\.\. ok", out)
    if len(passed) != EXPECTED_TESTS:
        print(f"FAIL: expected {EXPECTED_TESTS} passing tests, saw {len(passed)}: {passed}")
        return 1
    if "FAILED" in out:
        print("FAIL: cargo output contains a failure")
        return 1
    if f"test result: ok. {EXPECTED_TESTS} passed; 0 failed" not in out:
        print("FAIL: lib test summary line missing or unexpected")
        return 1

    print(f"verified tests: {', '.join(sorted(passed))}")
    print("ATLAS-412 PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
