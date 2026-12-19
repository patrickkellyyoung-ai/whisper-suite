from __future__ import annotations

import importlib.util
import unittest
from pathlib import Path
from unittest.mock import patch
import xml.etree.ElementTree as ET


ROOT = Path(__file__).resolve().parents[1]
GATE_PATH = ROOT / "atlas" / "native" / "cutover" / "final_suite_gate.py"
SPEC = importlib.util.spec_from_file_location("atlas_final_suite_gate", GATE_PATH)
gate = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(gate)


class FinalSuiteGateTests(unittest.TestCase):
    def test_junit_parser_counts_failures_and_skips_and_rejects_both(self):
        xml = ET.fromstring(
            '<testsuites><testsuite>'
            '<testcase name="pass" />'
            '<testcase name="fail"><failure>numerical mismatch</failure></testcase>'
            '<testcase name="skip"><skipped /></testcase>'
            '</testsuite></testsuites>')
        def fake_run(command, _cwd, _timeout):
            report_arg = next(arg for arg in command if arg.startswith("--junitxml="))
            Path(report_arg.split("=", 1)[1]).write_text(ET.tostring(xml, encoding="unicode"), encoding="utf-8")
            return 1, "real pytest output", None

        with patch.object(gate, "_run", side_effect=fake_run):
            result = gate._pytest_suite(ROOT, ROOT / "tests", 10)
        self.assertEqual((result["tests"], result["failed"], result["skipped"]), (3, 1, 1))
        self.assertFalse(result["ok"])

    def test_missing_test_tree_and_empty_collection_fail_closed(self):
        missing = gate._pytest_suite(ROOT, ROOT / "tests" / "does-not-exist", 10)
        empty_xml = ET.fromstring("<testsuites />")
        def fake_run(command, _cwd, _timeout):
            report_arg = next(arg for arg in command if arg.startswith("--junitxml="))
            Path(report_arg.split("=", 1)[1]).write_text(ET.tostring(empty_xml, encoding="unicode"), encoding="utf-8")
            return 5, "no tests collected", None

        with patch.object(gate, "_run", side_effect=fake_run):
            empty = gate._pytest_suite(ROOT, ROOT / "tests", 10)
        self.assertFalse(missing["ok"])
        self.assertFalse(empty["ok"])
        self.assertEqual(empty["tests"], 0)

    def test_timeout_and_nonpositive_timeout_are_rejected(self):
        with patch.object(gate, "_run", return_value=(None, "pytest stalled", "timed out after 1s")):
            result = gate._pytest_suite(ROOT, ROOT / "tests", 1)
        self.assertFalse(result["ok"])
        self.assertIn("timed out", result["reason"])
        with self.assertRaises(ValueError):
            gate.run_gate(ROOT, 0)

    def test_cargo_summary_requires_nonempty_passing_test_output(self):
        with patch.object(gate, "_run", return_value=(0, "test result: ok. 4 passed; 0 failed", None)):
            passed = gate._cargo_suite(ROOT, 5)
        with patch.object(gate, "_run", return_value=(0, "build finished without test output", None)):
            empty = gate._cargo_suite(ROOT, 5)
        self.assertTrue(passed["ok"])
        self.assertEqual(passed["passed"], 4)
        self.assertFalse(empty["ok"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
