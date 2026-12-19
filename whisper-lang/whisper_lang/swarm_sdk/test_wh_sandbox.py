"""WHISP2-110-R2: `.wh` sandbox timeout and memory-cap enforcement tests.

Every case runs a real Whisper Lang program through wh_sandbox.run_source, which starts
a separate child interpreter and executes the program on the Whisper VM. Timeouts,
memory limits and output caps are checked against what the child actually did; nothing
is simulated.
"""
import os
import sys
import tempfile
import time
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import wh_sandbox as S  # noqa: E402

HELLO_WH = 'fn main():\n    print("hi")\n    return true\n'

# Never terminates on its own: must be killed by the timeout.
INFINITE_WH = (
    "fn main():\n"
    "    let i = 0\n"
    "    while true:\n"
    "        i = i + 1\n"
    "    return true\n"
)

# Prints far more than a small output cap allows.
SPAM_WH = (
    "fn main():\n"
    "    let i = 0\n"
    "    while i < 100000:\n"
    '        print("xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx")\n'
    "        i = i + 1\n"
    "    return true\n"
)

# Doubles a string 40 times: about 1 TB, must hit the memory cap.
MEMORY_HOG_WH = (
    "fn main():\n"
    '    let s = "x"\n'
    "    let i = 0\n"
    "    while i < 40:\n"
    "        s = s + s\n"
    "        i = i + 1\n"
    "    return true\n"
)

# Doubles a string 12 times: about 4 KB, must stay under the cap.
SMALL_ALLOC_WH = (
    "fn main():\n"
    '    let s = "x"\n'
    "    let i = 0\n"
    "    while i < 12:\n"
    "        s = s + s\n"
    "        i = i + 1\n"
    '    print("SMALL_OK")\n'
    "    return true\n"
)


class TimeoutTests(unittest.TestCase):
    def test_infinite_loop_is_killed_at_the_timeout(self):
        started = time.perf_counter()
        res = S.run_source(INFINITE_WH, timeout=1.0, memory_mb=256)
        wall = time.perf_counter() - started
        self.assertTrue(res.timed_out)
        self.assertFalse(res.ok)
        self.assertEqual(res.cpu_limit_seconds, 1.0)
        self.assertLess(wall, 10.0, "timed-out child must not outlive the sandbox")

    def test_program_finishing_within_timeout_is_ok(self):
        res = S.run_source(HELLO_WH, timeout=5.0, memory_mb=256)
        self.assertTrue(res.ok, res.error)
        self.assertFalse(res.timed_out)
        self.assertEqual(res.returncode, 0)
        self.assertIn("hi", res.output)

    def test_timeout_bounds_are_enforced_before_running(self):
        for bad in (0, 0.05, 301, float("nan"), float("inf"), True):
            with self.subTest(timeout=bad):
                with self.assertRaises(S.SandboxError):
                    S.run_source(HELLO_WH, timeout=bad)


class MemoryCapTests(unittest.TestCase):
    def test_memory_hog_hits_the_cap_and_fails(self):
        res = S.run_source(MEMORY_HOG_WH, timeout=20.0, memory_mb=64)
        self.assertFalse(res.ok)
        self.assertFalse(res.timed_out)
        self.assertNotEqual(res.returncode, 0)
        self.assertIn("MemoryError", res.error)
        self.assertEqual(res.memory_limit_bytes, 64 * 1024 * 1024)

    def test_small_allocation_passes_under_the_same_cap(self):
        res = S.run_source(SMALL_ALLOC_WH, timeout=20.0, memory_mb=64)
        self.assertTrue(res.ok, res.error)
        self.assertIn("SMALL_OK", res.output)

    def test_memory_limit_bounds_are_enforced_before_running(self):
        for bad in (32, 8193, True, 128.0):
            with self.subTest(memory_mb=bad):
                with self.assertRaises(S.SandboxError):
                    S.run_source(HELLO_WH, memory_mb=bad)


class OutputCapTests(unittest.TestCase):
    def test_output_beyond_the_cap_is_cut_off(self):
        res = S.run_source(SPAM_WH, timeout=10.0, memory_mb=256, output_bytes=2000)
        self.assertFalse(res.ok)
        self.assertEqual(res.returncode, 124)
        self.assertLessEqual(len(res.output.encode("utf-8")), 2000)
        self.assertEqual(res.output_limit_bytes, 2000)

    def test_output_cap_bounds_are_enforced(self):
        with self.assertRaises(S.SandboxError):
            S.run_source(HELLO_WH, output_bytes=0)
        with self.assertRaises(S.SandboxError):
            S.run_source(HELLO_WH, output_bytes=S.MAX_OUTPUT_BYTES + 1)


class HostAccessTests(unittest.TestCase):
    def test_blocked_host_tokens_are_rejected_before_any_run(self):
        for word in ("import", "open", "exec", "eval", "getattr", "__import__"):
            with self.subTest(token=word):
                src = f"fn main():\n    let x = {word}\n    return true\n"
                if word == "import":
                    src = "import os\nfn main():\n    return true\n"
                with self.assertRaises(S.SandboxError):
                    S.run_source(src)

    def test_source_size_limit_is_enforced(self):
        big = "# " + "a" * (S.MAX_SOURCE_BYTES + 10) + "\nfn main():\n    return true\n"
        with self.assertRaises(S.SandboxError):
            S.run_source(big)

    def test_empty_source_is_rejected(self):
        with self.assertRaises(S.SandboxError):
            S.run_source("   \n  ")

    def test_lexer_error_is_reported_as_sandbox_error(self):
        with self.assertRaises(S.SandboxError):
            S.run_source('fn main():\n    let s = "unterminated\n')


class RunFileTests(unittest.TestCase):
    def test_run_file_executes_a_real_file(self):
        with tempfile.TemporaryDirectory(prefix="whisp2_110_") as d:
            p = Path(d) / "hello.wh"
            p.write_bytes(HELLO_WH.encode("utf-8"))
            res = S.run_file(p, timeout=5.0, memory_mb=256)
            self.assertTrue(res.ok, res.error)
            self.assertIn("hi", res.output)

    def test_run_file_missing_path_is_a_sandbox_error(self):
        with self.assertRaises(S.SandboxError):
            S.run_file(Path(tempfile.gettempdir()) / "whisp2_110_missing_nope.wh")


def main() -> int:
    import unittest as ut
    suite = ut.TestSuite()
    for case in (TimeoutTests, MemoryCapTests, OutputCapTests, HostAccessTests, RunFileTests):
        suite.addTests(ut.defaultTestLoader.loadTestsFromTestCase(case))
    result = ut.TextTestRunner(verbosity=2).run(suite)
    if result.wasSuccessful() and not result.skipped:
        print("WHISP2_110_OK: .wh sandbox timeout and memory-cap suite verified")
        return 0
    return 1


if __name__ == "__main__":
    sys.exit(main())
