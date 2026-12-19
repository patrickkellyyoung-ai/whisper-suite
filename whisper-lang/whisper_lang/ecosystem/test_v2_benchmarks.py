"""Tests for the v2.0 showcase benchmark (WHISP2-143). Small N keeps these fast."""
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import v2_benchmarks as B  # noqa: E402


class ReferenceTests(unittest.TestCase):
    def test_small_known_values(self):
        self.assertEqual(B.reference_checksum(1), 0)        # i=0 -> 0
        self.assertEqual(B.reference_checksum(2), 1)        # 0 + 1
        self.assertEqual(B.reference_checksum(3), 5)        # 0 + 1 + 4
        self.assertEqual(B.reference_checksum(4), 14)       # 0 + 1 + 4 + 9

    def test_modulus_is_applied_each_step(self):
        # i = 1001 gives i*i = 1002001, which exceeds the modulus; the running value must stay reduced
        acc = B.reference_checksum(1002)
        self.assertLess(acc, B.MOD)

    def test_n_validation(self):
        for bad in (0, -1, True, 2.5, "10"):
            with self.subTest(n=bad):
                with self.assertRaises(ValueError):
                    B._validate_n(bad)
        B._validate_n(1)

    def test_repeats_validation(self):
        with self.assertRaises(ValueError):
            B.build_report(10, 0)


class RowTests(unittest.TestCase):
    N = 2000

    def test_python_row_matches_reference(self):
        row = B.bench_python(self.N, 2)
        self.assertEqual(row.status, "OK")
        self.assertEqual(row.checksum, B.reference_checksum(self.N))
        self.assertEqual(len(row.samples_ms), 2)
        self.assertGreater(row.median_ms, 0)

    def test_whisper_vm_row_matches_reference(self):
        row = B.bench_whisper(self.N, 1)
        self.assertEqual(row.status, "OK", row.note)
        self.assertEqual(row.checksum, B.reference_checksum(self.N))

    def test_rust_row_is_verified_or_honestly_unavailable(self):
        with tempfile.TemporaryDirectory(prefix="v2bench_t_") as d:
            row = B.bench_rust(self.N, 1, Path(d))
        if shutil.which("rustc") is None:
            self.assertEqual(row.status, "UNAVAILABLE")
            self.assertIsNone(row.median_ms)
        else:
            self.assertEqual(row.status, "OK", row.note)
            self.assertEqual(row.checksum, B.reference_checksum(self.N))

    def test_go_row_reports_unavailable_when_toolchain_missing(self):
        with tempfile.TemporaryDirectory(prefix="v2bench_t_") as d:
            row = B.bench_go(self.N, 1, Path(d))
        if shutil.which("go") is None:
            self.assertEqual(row.status, "UNAVAILABLE")
            self.assertIsNone(row.checksum)
            self.assertIsNone(row.median_ms)
            self.assertIn("not measured", row.note)
        else:
            self.assertIn(row.status, ("OK", "ERROR"))


class GateTests(unittest.TestCase):
    def test_wrong_checksum_is_marked_fail_and_timing_is_withheld(self):
        # Replace the Python row with one that returns a wrong checksum; build_report must gate it.
        original = B.bench_python

        def wrong(n, repeats):
            return B.Row("Python 3 (CPython)", "OK", checksum=-1, median_ms=1.0, samples_ms=[1.0])

        B.bench_python = wrong
        try:
            rows, expected = B.build_report(500, 1)
        finally:
            B.bench_python = original
        gated = [r for r in rows if r.language == "Python 3 (CPython)"][0]
        self.assertEqual(gated.status, "FAIL")
        self.assertIsNone(gated.median_ms)
        self.assertIn(str(expected), gated.note)

    def test_no_row_reports_a_wrong_checksum_as_ok(self):
        rows, expected = B.build_report(500, 1)
        for r in rows:
            if r.status == "OK":
                self.assertEqual(r.checksum, expected, r.language)

    def test_build_report_has_all_four_languages(self):
        rows, expected = B.build_report(500, 1)
        self.assertEqual(len(rows), 4)
        names = " ".join(r.language for r in rows)
        for lang in ("Python", "Whisper", "Rust", "Go"):
            self.assertIn(lang, names)
        self.assertEqual(expected, B.reference_checksum(500))
        for r in rows:
            if r.status == "OK":
                self.assertEqual(r.checksum, expected)


class RenderTests(unittest.TestCase):
    def test_markdown_lists_every_row_and_the_reference(self):
        rows = [
            B.Row("Python 3 (CPython)", "OK", 5, 1.23, [1.23]),
            B.Row("Go", "UNAVAILABLE", note="go toolchain not installed on this host; not measured"),
        ]
        text = B.render_markdown(rows, 3, 1, 5)
        self.assertIn("Reference checksum: `5`", text)
        self.assertIn("| Python 3 (CPython) | OK | 5 | 1.23 |", text)
        self.assertIn("| Go | UNAVAILABLE | - | - |", text)

    def test_markdown_shows_no_number_for_a_failed_row(self):
        rows = [B.Row("Bad", "FAIL", checksum=9, median_ms=None, note="checksum mismatch")]
        text = B.render_markdown(rows, 3, 1, 5)
        self.assertIn("| Bad | FAIL | 9 | - |", text)


def main() -> int:
    import unittest as ut
    suite = ut.TestSuite()
    for case in (ReferenceTests, RowTests, GateTests, RenderTests):
        suite.addTests(ut.defaultTestLoader.loadTestsFromTestCase(case))
    result = ut.TextTestRunner(verbosity=2).run(suite)
    if result.wasSuccessful() and not result.skipped:
        print("V2_BENCH_TESTS_OK: checksum gate and honest-unavailable rows verified")
        return 0
    return 1


if __name__ == "__main__":
    sys.exit(main())
