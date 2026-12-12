"""ATLAS-044 acceptance: run the real Rust tests for atlas_core/src/gguf/reader.rs.

Runs `cargo test --lib gguf::reader` and checks the output, so the Rust
suite (not this wrapper) is the evidence. Requires the zero-error golden test
(GGUF F32 tensors vs the PyTorch safetensors reference) to be present and to
pass, plus the zero-copy and reference-count tests.

    python test_cargo_atlas_044.py   ->  ATLAS_044_GGUF_READER PASS
"""
import re
import shutil
import subprocess
import sys
import unittest
from pathlib import Path

CRATE = Path(__file__).resolve().parent.parent
REQUIRED = [
    "golden_f32_gguf_matches_pytorch_safetensors_with_zero_error",
    "golden_f32_views_borrow_straight_from_the_mapping",
    "slices_point_into_the_mapping_not_a_copy",
    "view_is_reference_counted_and_outlives_reader",
    "reads_v2_layout_with_u32_lengths",
    "misaligned_tensor_offset_rejected",
    "golden_corrupt_files_are_rejected",
]


class TestCargoAtlas044(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cargo = shutil.which("cargo")
        if cargo is None:
            raise unittest.SkipTest("cargo not installed")
        proc = subprocess.run([cargo, "test", "--lib", "gguf::reader", "--", "--test-threads=1"],
                              cwd=str(CRATE), capture_output=True, text=True, timeout=900,
                              encoding="utf-8", errors="replace")
        cls.out = proc.stdout + proc.stderr
        cls.rc = proc.returncode

    def test_cargo_exit_zero(self):
        self.assertEqual(self.rc, 0, msg=self.out[-3000:])

    def test_no_failures_and_enough_tests_ran(self):
        m = re.search(r"test result: ok\. (\d+) passed; (\d+) failed", self.out)
        self.assertIsNotNone(m, msg=self.out[-2000:])
        self.assertEqual(int(m.group(2)), 0)
        self.assertGreaterEqual(int(m.group(1)), 21)

    def test_required_tests_ran_and_passed(self):
        for name in REQUIRED:
            self.assertRegex(self.out, r"gguf::reader::tests::%s \.\.\. ok" % re.escape(name))


if __name__ == "__main__":
    result = unittest.main(verbosity=2, exit=False).result
    if result.wasSuccessful() and result.testsRun >= 3 and not result.skipped:
        print("ATLAS_044_GGUF_READER PASS")
        sys.exit(0)
    sys.exit(1)
