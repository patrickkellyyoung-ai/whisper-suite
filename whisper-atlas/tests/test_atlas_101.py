"""ATLAS-101 executable acceptance test: tensor shape/stride/layout/view slicing.

Runs the `tensor` module's unit tests through cargo from the workspace root and
asserts that the shape, stride, contiguity and non-contiguous view cases really
executed and passed. Filtering to `tensor::` keeps the result about this
ticket's code; the crate still has to compile as a whole, which is the point.
"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CRATE = ROOT / "atlas_core"

# Every unit test ATLAS-101 adds. All of them must show up as passed.
REQUIRED_TESTS = (
    "contiguous_strides_are_row_major",
    "offsets_match_index_arithmetic_and_are_bounds_checked",
    "rank_mismatch_is_rejected",
    "contiguity_ignores_unit_axes_but_catches_gaps",
    "row_slice_stays_contiguous_and_reads_right_values",
    "column_slice_is_a_non_contiguous_view_of_the_same_bytes",
    "transposed_view_reads_transposed_order",
    "slice_ranges_are_validated",
    "buffers_are_size_checked_for_dtype",
    "quantised_dtypes_report_block_sizes",
    "block_quantised_views_are_not_scalar_readable",
    "contiguity_of_an_offset_view_is_decided_by_its_own_layout",
)


def run_cargo() -> tuple[int, str]:
    proc = subprocess.run(
        ["cargo", "test", "tensor::", "--", "--test-threads=1"],
        cwd=str(CRATE), capture_output=True, text=True, timeout=600,
    )
    return proc.returncode, proc.stdout + proc.stderr


def main() -> int:
    source = (CRATE / "src" / "tensor.rs").read_text(encoding="utf-8")
    registered = "pub mod tensor;" in (CRATE / "src" / "lib.rs").read_text(encoding="utf-8")
    print(f"tensor.rs is {len(source.splitlines())} lines; registered in lib.rs: {registered}")
    if not registered:
        print("ATLAS-101 FAIL: tensor module is not part of the crate")
        return 1

    code, output = run_cargo()
    print(output[-4000:])

    missing = [name for name in REQUIRED_TESTS if f"tensor::tests::{name} ... ok" not in output]
    failed = [name for name in REQUIRED_TESTS if f"tensor::tests::{name} ... FAILED" in output]
    print(f"executed and passed: {len(REQUIRED_TESTS) - len(missing)}/{len(REQUIRED_TESTS)}")
    if missing:
        print(f"ATLAS-101 FAIL: did not pass: {missing}")
        return 1
    if failed:
        print(f"ATLAS-101 FAIL: reported failure: {failed}")
        return 1
    if code != 0:
        print(f"ATLAS-101 FAIL: cargo exited {code}")
        return 1
    if "test result: ok." not in output:
        print("ATLAS-101 FAIL: no successful test summary")
        return 1

    print("TENSOR_LAYOUT_OK")
    print("ATLAS-101 PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
