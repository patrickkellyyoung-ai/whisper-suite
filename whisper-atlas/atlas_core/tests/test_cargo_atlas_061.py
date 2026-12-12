"""ATLAS-061 acceptance: Safetensors zero-copy reader vs a PyTorch golden reference.

1. Loads the golden single-file safetensors with PyTorch
   (`safetensors.torch.load_file`) and dumps every tensor's raw float32 bytes
   to a temp reference file (`u32 name_len | name | u64 nbytes | bytes`).
2. Runs `cargo test --lib safetensors::reader` with ATLAS_TORCH_REF pointing at
   that dump. The Rust test reads the same model through the zero-copy mmap
   reader and asserts every byte and every f32 equals PyTorch's (0.0 error);
   it prints `TORCH_REF_COMPARED=<n>` which this wrapper requires to be 21.
3. Requires the zero-copy / refcount / validation tests to have run and passed.

    python test_cargo_atlas_061.py   ->  ATLAS_061_SAFETENSORS_READER PASS
"""
import os
import re
import shutil
import struct
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

CRATE = Path(__file__).resolve().parent.parent
FIXTURE = CRATE.parent / "fixtures" / "golden_llama_tiny" / "single_safetensors" / "model.safetensors"
REQUIRED = [
    "torch_reference_dump_matches_with_zero_error_when_provided",
    "golden_single_file_matches_gguf_reference_with_zero_error",
    "golden_views_borrow_straight_from_the_mapping",
    "golden_sharded_files_equal_the_single_file_tensor_for_tensor",
    "slices_point_into_the_mapping_not_a_copy",
    "view_is_reference_counted_and_outlives_reader",
    "gaps_overlaps_and_trailing_bytes_rejected",
    "size_mismatch_and_overflow_rejected",
    "duplicate_keys_rejected",
    "all_dtype_sizes_validate_against_shape",
]


def dump_torch_reference(dest: Path) -> int:
    from safetensors.torch import load_file  # imported lazily: a missing torch must FAIL, not skip

    tensors = load_file(str(FIXTURE))
    with open(dest, "wb") as fh:
        for name, t in tensors.items():
            raw = t.detach().cpu().contiguous().numpy().tobytes()
            nm = name.encode("utf-8")
            fh.write(struct.pack("<I", len(nm)) + nm + struct.pack("<Q", len(raw)) + raw)
    return len(tensors)


class TestCargoAtlas061(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cargo = shutil.which("cargo")
        if cargo is None:
            raise unittest.SkipTest("cargo not installed")
        cls.tmp = tempfile.mkdtemp(prefix="atlas061_ref_")
        cls.ref = Path(cls.tmp) / "torch_reference.bin"
        cls.n_ref = dump_torch_reference(cls.ref)
        env = dict(os.environ, ATLAS_TORCH_REF=str(cls.ref))
        proc = subprocess.run([cargo, "test", "--lib", "safetensors::reader", "--", "--nocapture", "--test-threads=1"],
                              cwd=str(CRATE), capture_output=True, text=True, timeout=900, env=env,
                              encoding="utf-8", errors="replace")
        cls.out = proc.stdout + proc.stderr
        cls.rc = proc.returncode

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def test_pytorch_loaded_all_21_tensors(self):
        self.assertEqual(self.n_ref, 21)
        self.assertGreater(self.ref.stat().st_size, 400_000)

    def test_cargo_exit_zero(self):
        self.assertEqual(self.rc, 0, msg=self.out[-3000:])

    def test_no_failures_and_enough_tests_ran(self):
        m = re.search(r"test result: ok\. (\d+) passed; (\d+) failed", self.out)
        self.assertIsNotNone(m, msg=self.out[-2000:])
        self.assertEqual(int(m.group(2)), 0)
        self.assertGreaterEqual(int(m.group(1)), 26)

    def test_torch_comparison_actually_ran_with_zero_error(self):
        m = re.search(r"TORCH_REF_COMPARED=(\d+) FLOATS=(\d+) MAX_ABS_ERR=0\.0", self.out)
        self.assertIsNotNone(m, msg="Rust test did not report a PyTorch comparison:\n" + self.out[-1500:])
        self.assertEqual(int(m.group(1)), 21)
        self.assertGreater(int(m.group(2)), 100_000)

    def test_required_tests_ran_and_passed(self):
        for name in REQUIRED:
            # --nocapture lets the torch test print its TORCH_REF line between "..." and "ok".
            self.assertRegex(self.out, r"safetensors::reader::tests::%s \.\.\. (?:TORCH_REF_COMPARED=[^\n]*\n)?ok\b" % re.escape(name))
            self.assertNotRegex(self.out, r"safetensors::reader::tests::%s \.\.\. FAILED" % re.escape(name))


if __name__ == "__main__":
    result = unittest.main(verbosity=2, exit=False).result
    if result.wasSuccessful() and result.testsRun >= 5 and not result.skipped:
        print("ATLAS_061_SAFETENSORS_READER PASS")
        sys.exit(0)
    sys.exit(1)
