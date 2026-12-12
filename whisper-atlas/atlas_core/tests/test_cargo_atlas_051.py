"""ATLAS-051 acceptance: run the real Rust lifetime stress test.

Runs `cargo test --test gguf_lifetime` and requires every named stress test
to have run and passed (200 loop cycles, 200 threaded cycles, views outliving
the reader, exclusive-open proof that the file handle is released, error
paths that must not leak).

    python test_cargo_atlas_051.py   ->  ATLAS_051_GGUF_LIFETIME PASS
"""
import re
import shutil
import subprocess
import sys
import unittest
from pathlib import Path

CRATE = Path(__file__).resolve().parent.parent
REQUIRED = [
    "open_read_close_200_times_is_stable_and_leak_free",
    "file_is_deletable_after_every_close_so_the_handle_is_released",
    "live_view_pins_the_mapping_until_the_last_clone_drops",
    "threads_open_read_close_200_times_with_identical_bytes",
    "one_shared_reader_serves_many_threads_concurrently",
    "views_sent_to_threads_survive_the_reader_being_dropped",
    "failed_opens_do_not_leak_handles",
]


class TestCargoAtlas051(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cargo = shutil.which("cargo")
        if cargo is None:
            raise unittest.SkipTest("cargo not installed")
        proc = subprocess.run([cargo, "test", "--test", "gguf_lifetime"], cwd=str(CRATE),
                              capture_output=True, text=True, timeout=900, encoding="utf-8", errors="replace")
        cls.out = proc.stdout + proc.stderr
        cls.rc = proc.returncode

    def test_cargo_exit_zero(self):
        self.assertEqual(self.rc, 0, msg=self.out[-3000:])

    def test_all_seven_stress_tests_passed_none_failed(self):
        m = re.search(r"test result: ok\. (\d+) passed; (\d+) failed", self.out)
        self.assertIsNotNone(m, msg=self.out[-2000:])
        self.assertEqual(int(m.group(1)), len(REQUIRED))
        self.assertEqual(int(m.group(2)), 0)

    def test_every_required_test_ran(self):
        for name in REQUIRED:
            self.assertRegex(self.out, r"test %s \.\.\. ok" % re.escape(name))


if __name__ == "__main__":
    result = unittest.main(verbosity=2, exit=False).result
    if result.wasSuccessful() and result.testsRun >= 3 and not result.skipped:
        print("ATLAS_051_GGUF_LIFETIME PASS")
        sys.exit(0)
    sys.exit(1)
