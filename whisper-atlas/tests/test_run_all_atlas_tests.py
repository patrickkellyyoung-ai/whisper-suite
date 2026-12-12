from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

RUNNER = Path(__file__).resolve().parents[1] / "scripts" / "run_all_atlas_tests.py"
spec = importlib.util.spec_from_file_location("atlas_regression_runner", RUNNER)
runner = importlib.util.module_from_spec(spec)
spec.loader.exec_module(runner)


class RegressionRunnerTests(unittest.TestCase):
    def project(self, root: Path, *, fail_rust: bool = False, fail_python: bool = False,
                skip_python: bool = False) -> None:
        (root / "src").mkdir()
        (root / "tests" / "qa").mkdir(parents=True)
        (root / "Cargo.toml").write_text(
            '[package]\nname="atlas_runner_fixture"\nversion="0.1.0"\nedition="2021"\n')
        expected = 4 if fail_rust else 5
        (root / "src" / "lib.rs").write_text(
            'pub fn add(a:i32,b:i32)->i32 { a+b }\n'
            f'#[test] fn arithmetic() {{ assert_eq!(add(2,3),{expected}); }}\n')
        expected_python = "WRONG" if fail_python else "ATLAS"
        source = (f'def test_normalize():\n    assert "atlas".upper() == "{expected_python}"\n')
        if skip_python:
            source = 'import pytest\n@pytest.mark.skip(reason="no GPU")\n' + source
        (root / "tests" / "qa" / "test_nested.py").write_text(source)

    def invoke(self, root: Path) -> tuple[subprocess.CompletedProcess, dict]:
        report = root / "report.json"
        process = subprocess.run(
            [sys.executable, str(RUNNER), "--project-root", str(root),
             "--report", str(report), "--timeout", "30"],
            capture_output=True, text=True, timeout=90)
        return process, json.loads(report.read_text())

    def test_real_cargo_and_nested_python_pass(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            self.project(root)
            process, report = self.invoke(root)
        self.assertEqual(process.returncode, 0, process.stdout + process.stderr)
        self.assertTrue(report["ok"])
        self.assertEqual([suite["gate"] for suite in report["suites"]], ["cargo", "python"])
        self.assertGreater(report["suites"][0]["passed"], 0)
        self.assertEqual(report["suites"][1]["tests"], 1)
        self.assertIn("ATLAS298_REGRESSION_OK", process.stdout)

    def test_either_real_suite_failure_is_nonzero_and_other_still_runs(self):
        for fail_rust, fail_python in ((True, False), (False, True)):
            with self.subTest(rust=fail_rust, python=fail_python):
                with tempfile.TemporaryDirectory() as directory:
                    root = Path(directory)
                    self.project(root, fail_rust=fail_rust, fail_python=fail_python)
                    process, report = self.invoke(root)
                self.assertEqual(process.returncode, 1, process.stdout + process.stderr)
                self.assertFalse(report["ok"])
                self.assertEqual(len(report["suites"]), 2)
                self.assertEqual(report["suites"][0]["ok"], not fail_rust)
                self.assertEqual(report["suites"][1]["ok"], not fail_python)

    def test_skipped_gpu_test_fails_gate(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            self.project(root, skip_python=True)
            process, report = self.invoke(root)
        self.assertEqual(process.returncode, 1)
        self.assertEqual(report["suites"][1]["skipped"], 1)
        self.assertFalse(report["ok"])

    def test_empty_python_and_missing_cargo_fail(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "tests").mkdir()
            with patch.object(runner.run_cargo.__globals__["shutil"], "which", return_value=None):
                report = runner.run_all(root, 30)
        self.assertFalse(report["ok"])
        self.assertIn("cargo not found", report["suites"][0]["reason"])
        self.assertFalse(report["suites"][1]["ok"])
        self.assertEqual(report["suites"][1]["tests"], 0)

    def test_timeout_and_invalid_config(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "tests").mkdir()
            with patch.object(runner.subprocess, "run",
                              side_effect=subprocess.TimeoutExpired(
                                  ["pytest"], 1, output=b"test_gpu: stalled")):
                result = runner.run_python(root, 1)
        self.assertFalse(result["ok"])
        self.assertIn("timed out", result["reason"])
        self.assertEqual(result["output_tail"], "test_gpu: stalled")
        with self.assertRaises(ValueError):
            runner.run_all(Path.cwd(), 0)


def main() -> None:
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(RegressionRunnerTests)
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    if not result.wasSuccessful():
        raise SystemExit(1)
    print("ATLAS298_RUNNER_TESTS_OK")


if __name__ == "__main__":
    main()
