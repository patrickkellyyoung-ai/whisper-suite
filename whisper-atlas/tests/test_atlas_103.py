"""ATLAS-103 executable acceptance test: parallel-row matmul dispatch.

Runs the `matmul_par` unit tests through cargo from the workspace root and
asserts that the bit-for-bit parity, band-partition, determinism and error
cases really executed and passed.
"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CRATE = ROOT / "atlas_core"

REQUIRED_TESTS = (
    "parallel_matches_serial_bit_for_bit_on_every_worker_count",
    "worker_bands_cover_every_row_exactly_once",
    "bands_are_balanced_for_awkward_row_counts",
    "uneven_last_band_is_correct",
    "repeated_runs_are_deterministic",
    "more_workers_than_rows_clamps_to_rows",
    "degenerate_shapes_follow_the_serial_contract",
    "bad_inputs_are_refused_before_any_thread_starts",
    "auto_entry_point_agrees_with_serial",
    "parallel_agrees_with_blocked_reference_at_other_blocks",
)


def main() -> int:
    source = (CRATE / "src" / "ops" / "matmul_par.rs").read_text(encoding="utf-8")
    registered = "pub mod matmul_par;" in (CRATE / "src" / "ops" / "mod.rs").read_text(encoding="utf-8")
    print(f"matmul_par.rs is {len(source.splitlines())} lines; registered in ops/mod.rs: {registered}")
    if not registered:
        print("ATLAS-103 FAIL: module is not part of the ops tree")
        return 1

    proc = subprocess.run(
        ["cargo", "test", "matmul_par::", "--", "--test-threads=1"],
        cwd=str(CRATE), capture_output=True, text=True, timeout=600,
    )
    output = proc.stdout + proc.stderr
    print(output[-4000:])

    missing = [n for n in REQUIRED_TESTS if f"matmul_par::tests::{n} ... ok" not in output]
    print(f"executed and passed: {len(REQUIRED_TESTS) - len(missing)}/{len(REQUIRED_TESTS)}")
    if missing:
        print(f"ATLAS-103 FAIL: did not pass: {missing}")
        return 1
    if proc.returncode != 0:
        print(f"ATLAS-103 FAIL: cargo exited {proc.returncode}")
        return 1
    if "test result: ok." not in output:
        print("ATLAS-103 FAIL: no successful test summary")
        return 1

    print("PARALLEL_MATMUL_OK")
    print("ATLAS-103 PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
