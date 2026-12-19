"""Regression tests for Python-to-Whisper scanning of real swarm utilities."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT / "whisper_lang") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "whisper_lang"))

from whisper_lang.swarm_sdk.py2wh_transpiler import TranslationError, translate_source


def real_utility_files() -> list[Path]:
    """Choose twenty checked-in SDK utilities, not generated probe files."""
    sdk = REPO_ROOT / "whisper_lang" / "whisper_lang" / "swarm_sdk"
    names = [
        "agent_fixits.py", "agent_wh_prompts.py", "agora_wh_runner.py",
        "py2wh_transpiler.py", "test_agora_wh.py", "test_wh_ffi.py",
        "test_wh_fraud.py", "test_wh_playground.py", "test_wh_sandbox.py",
        "test_whisp2_095_agent_wh_prompts.py", "wh_bench.py", "wh_c_abi.py",
        "wh_cover_rt.py", "wh_coverage.py", "wh_fraud_check.py",
        "wh_json_report.py", "wh_licenses.py", "wh_py_ffi.py",
    ]
    paths = [sdk / name for name in names]
    paths.extend([
        REPO_ROOT / "whisper_lang" / "whisper_lang" / "cli" / "__init__.py",
        REPO_ROOT / "whisper_lang" / "whisper_lang" / "stdlib" / "__init__.py",
    ])
    if len(paths) != 20 or any(not path.is_file() for path in paths):
        raise AssertionError("the 20-file real utility manifest is incomplete")
    return paths


class Py2WhRealUtilityTests(unittest.TestCase):
    def test_twenty_real_utilities_translate_or_report_supported_limit(self):
        files = real_utility_files()
        successful = 0
        diagnosed = 0
        for path in files:
            source = path.read_text(encoding="utf-8")
            with self.subTest(file=path.relative_to(REPO_ROOT)):
                try:
                    first = translate_source(source, filename=str(path))
                    second = translate_source(source, filename=str(path))
                except TranslationError as exc:
                    diagnosed += 1
                    self.assertIsInstance(exc.line, (int, type(None)))
                    if exc.line is not None:
                        self.assertGreaterEqual(exc.line, 1)
                    self.assertTrue(str(exc).strip())
                else:
                    successful += 1
                    self.assertTrue(first.strip())
                    self.assertEqual(first, second)
        self.assertEqual(successful + diagnosed, 20)
        self.assertGreaterEqual(successful, 2, "core utility modules should translate")
        self.assertGreater(diagnosed, 0, "unsupported Python must be diagnosed")

    def test_supported_function_and_loop_emit_stable_whisper(self):
        source = """def sum_to(limit: int) -> int:
    total: int = 0
    for value in range(limit):
        total += value
    return total
"""
        expected = (
            "fn sum_to(limit: i64) -> i64:\n"
            "    let total: i64 = 0\n"
            "    for value in range(limit):\n"
            "        total += value\n"
            "    return total\n"
        )
        self.assertEqual(translate_source(source, filename="sum_to.py"), expected)

    def test_unsupported_syntax_reports_source_line(self):
        source = "value = 1\nif value not in [2, 3]:\n    value = 4\n"
        with self.assertRaises(TranslationError) as caught:
            translate_source(source, filename="membership.py")
        self.assertEqual(caught.exception.line, 2)
        self.assertIn("line 2", str(caught.exception))


def main() -> int:
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(Py2WhRealUtilityTests)
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    if result.wasSuccessful():
        print("PY2WH_REAL_UTILITY_TESTS_PASS")
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
