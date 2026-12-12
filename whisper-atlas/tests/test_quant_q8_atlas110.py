"""Harness for ATLAS-110: runs the Rust Q8_0 kernel tests and prints the token.

The kernel lives in Rust (`atlas_core/src/ops/quant_q8.rs`); this script is the
executable evidence required by the board: it runs the real `cargo test`
filter for that module and only prints the pass token when cargo reports all
selected tests passing.

Pass token: ATLAS-110 PASS
"""
import os
import re
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CRATE = os.path.join(ROOT, "atlas_core")
FILTER = "quant_q8"
PASS_TOKEN = "ATLAS-110 PASS"
EXPECTED_TESTS = 11


def run_cargo() -> subprocess.CompletedProcess:
    return subprocess.run(
        ["cargo", "test", "--lib", FILTER],
        cwd=CRATE,
        capture_output=True,
        text=True,
    )


def main() -> int:
    proc = run_cargo()
    output = (proc.stdout or "") + (proc.stderr or "")
    sys.stdout.write(output)
    if proc.returncode != 0:
        print("cargo test failed", file=sys.stderr)
        return 1

    match = re.search(r"test result: ok\. (\d+) passed; (\d+) failed", output)
    if not match:
        print("could not find a test summary in cargo output", file=sys.stderr)
        return 1
    passed, failed = int(match.group(1)), int(match.group(2))
    if failed or passed != EXPECTED_TESTS:
        print(
            f"expected {EXPECTED_TESTS} passing tests, cargo reported "
            f"{passed} passed / {failed} failed",
            file=sys.stderr,
        )
        return 1
    print(PASS_TOKEN)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
