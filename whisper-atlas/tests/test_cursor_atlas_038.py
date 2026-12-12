"""ATLAS-038 acceptance: run the real atlas_core cursor tests through cargo.

Asserts cargo exits 0 AND that the cursor module's own tests were executed
(not merely filtered out), so the result cannot pass on an empty selection.
"""
import subprocess
import sys
import unittest
from pathlib import Path

CRATE = Path(__file__).resolve().parents[1] / "atlas_core"


class TestCursorAtlas038(unittest.TestCase):
    def test_cursor_module_tests_pass_under_cargo(self):
        r = subprocess.run(
            ["cargo", "test", "-p", "atlas_core", "--lib", "cursor"],
            cwd=str(CRATE.parent),
            capture_output=True,
            text=True,
        )
        out = r.stdout + r.stderr
        self.assertEqual(r.returncode, 0, msg=out)
        self.assertIn("8 passed; 0 failed", out, msg=out)
        for name in (
            "truncated_u32_returns_err_not_panic",
            "oversized_string_length_rejected_before_allocation",
            "every_truncation_of_a_full_record_errs_without_panic",
        ):
            self.assertIn(f"cursor::tests::{name} ... ok", out, msg=out)


if __name__ == "__main__":
    sys.exit(0 if unittest.main(exit=False, verbosity=2).result.wasSuccessful() else 1)
