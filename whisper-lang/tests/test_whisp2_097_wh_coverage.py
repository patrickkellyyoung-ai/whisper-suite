"""Tests for whisper_lang/swarm_sdk/wh_coverage.py (WHISP2-097-R2).

Runs instrumented .wh programs through the real Whisper CLI and checks the
executable-line analysis, probe placement, hit recording (including on a failed
assertion), LCOV and JSON output, refusal of unsupported sources, and a real run
against the shipped std_p2p.wh.

Run:  python -I tests\\test_whisp2_097_wh_coverage.py   (prints WHISP2-097-R2 PASS)
"""
from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SDK = ROOT / "whisper_lang" / "swarm_sdk"
if str(SDK) not in sys.path:
    sys.path.insert(0, str(SDK))

import wh_coverage as cov  # noqa: E402

SAMPLE = """\
fn classify(n) -> str:
    if n > 10:
        return "big"
    return "small"

fn main() -> i32:
    let label = classify(3)
    assert label == "small"
    let table = [
        1,
        2,
    ]
    return 0
"""


def write(directory: str, name: str, text: str) -> Path:
    path = Path(directory) / name
    path.write_text(text, encoding="utf-8")
    return path


class AnalysisTests(unittest.TestCase):
    def test_declarations_and_continuations_are_not_executable(self):
        lines = cov.executable_lines(SAMPLE)
        self.assertEqual(lines, [2, 3, 4, 7, 8, 9, 13])
        self.assertNotIn(1, lines)    # fn header
        self.assertNotIn(10, lines)   # list continuation
        self.assertNotIn(12, lines)   # closing bracket

    def test_pyimport_and_else_are_not_executable(self):
        src = ("pyimport math\n"
               "fn f(a) -> i64:\n"
               "    if a > 0:\n"
               "        return 1\n"
               "    else:\n"
               "        return 2\n")
        self.assertEqual(cov.executable_lines(src), [3, 4, 6])

    def test_keyword_prefix_is_matched_by_word_not_substring(self):
        src = "fn f() -> i64:\n    elsewhere = 1\n    return elsewhere\n"
        self.assertEqual(cov.executable_lines(src), [2, 3])

    def test_triple_quoted_strings_are_refused(self):
        with self.assertRaises(cov.CoverageError):
            cov.executable_lines('fn f() -> str:\n    return """x"""\n')

    def test_unbalanced_brackets_are_refused(self):
        with self.assertRaises(cov.CoverageError):
            cov.executable_lines("fn f():\n    let x = 1)\n")

    def test_brackets_inside_strings_do_not_count(self):
        src = "fn f() -> str:\n    let s = \"(((\"\n    return s\n"
        self.assertEqual(cov.executable_lines(src), [2, 3])


class InstrumentTests(unittest.TestCase):
    def test_runtime_import_is_first_and_probes_precede_statements(self):
        out = cov.instrument(SAMPLE, "f0").splitlines()
        self.assertEqual(out[0], cov.RUNTIME_IMPORT)
        self.assertIn('    cov.hit("f0", 2)', out)
        self.assertIn('        cov.hit("f0", 3)', out)

    def test_probe_count_equals_executable_count(self):
        out = cov.instrument(SAMPLE, "f0")
        self.assertEqual(out.count("cov.hit("), len(cov.executable_lines(SAMPLE)))

    def test_bad_file_id_rejected(self):
        with self.assertRaises(cov.CoverageError):
            cov.instrument(SAMPLE, "bad id")


class RunTests(unittest.TestCase):
    def test_sample_program_runs_and_reports_uncovered_branch(self):
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            path = write(tmp, "sample.wh", SAMPLE)
            report = cov.collect(path)
        self.assertEqual(report.uncovered, [3])
        self.assertEqual(report.hits[2], 1)
        self.assertEqual(report.hits[4], 1)
        self.assertEqual(report.percent, 85.71)

    def test_hits_are_recorded_when_an_assertion_fails(self):
        failing = SAMPLE.replace('assert label == "small"', 'assert label == "huge"')
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            path = write(tmp, "fails.wh", failing)
            code, output, hits, executable = cov.run_instrumented(path)
        self.assertNotEqual(code, 0, output)
        self.assertEqual(hits.get(8), 1)       # the failing assert line was reached
        self.assertNotIn(13, hits)              # return 0 never ran
        self.assertIn(13, executable)

    def test_real_deliverable_has_meaningful_coverage(self):
        target = ROOT / "whisper_lang" / "swarm_sdk" / "std_p2p.wh"
        report = cov.collect(target)
        self.assertGreater(len(report.executable), 40)
        self.assertGreater(report.percent, 80.0)
        self.assertEqual(report.uncovered, [n for n in report.executable if report.hits.get(n, 0) == 0])


class ReportTests(unittest.TestCase):
    def setUp(self):
        self.report = cov.CoverageReport("C:/x/sample.wh", [2, 3, 4], {2: 1, 4: 2})

    def test_lcov_structure(self):
        lcov = cov.to_lcov(self.report).splitlines()
        self.assertEqual(lcov[0], "TN:")
        self.assertEqual(lcov[1], "SF:C:/x/sample.wh")
        self.assertIn("DA:2,1", lcov)
        self.assertIn("DA:3,0", lcov)
        self.assertIn("DA:4,2", lcov)
        self.assertIn("LF:3", lcov)
        self.assertIn("LH:2", lcov)
        self.assertEqual(lcov[-1], "end_of_record")

    def test_json_shape_and_percent(self):
        data = cov.to_json(self.report)
        self.assertEqual(data["executable_lines"], 3)
        self.assertEqual(data["hit_lines"], 2)
        self.assertEqual(data["percent"], 66.67)
        self.assertEqual(data["uncovered"], [3])
        self.assertEqual(data["lines"], {"2": 1, "3": 0, "4": 2})
        json.dumps(data)

    def test_empty_program_is_fully_covered(self):
        self.assertEqual(cov.CoverageReport("x.wh", []).percent, 100.0)

    def test_cli_writes_both_reports(self):
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            src = write(tmp, "sample.wh", SAMPLE)
            lcov_out = Path(tmp) / "out.lcov"
            json_out = Path(tmp) / "out.json"
            code = cov.main(["run", str(src), "--lcov", str(lcov_out), "--json", str(json_out)])
            self.assertEqual(code, 0)
            self.assertIn("end_of_record", lcov_out.read_text(encoding="utf-8"))
            self.assertEqual(json.loads(json_out.read_text(encoding="utf-8"))["uncovered"], [3])


def main() -> int:
    suite = unittest.defaultTestLoader.loadTestsFromModule(sys.modules[__name__])
    result = unittest.TextTestRunner(verbosity=1).run(suite)
    if result.wasSuccessful():
        print("WHISP2-097-R2 PASS")
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
