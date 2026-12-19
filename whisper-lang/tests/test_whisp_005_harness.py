"""Acceptance test for WHISP-005: Machine-readable conformance fixture harness."""

from __future__ import annotations

import json
import os
import sys
import tempfile
from pathlib import Path

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from tests.conformance_harness import load_conformance_cases, run_conformance_suite  # noqa: E402


def test_conformance_harness_loads_and_reports_pass_fail() -> None:
    with tempfile.TemporaryDirectory() as tmpdir:
        root = Path(tmpdir)
        (root / "hello.wh").write_text('//@ stdout = hello\\n\n//@ exit = 0\nprint("hello")\n', encoding="utf-8")
        (root / "bad_type.wh").write_text("let x: int = \"oops\"\n", encoding="utf-8")
        (root / "bad_type.expect.json").write_text(
            json.dumps({
                "expected_stdout": "",
                "expected_exit_code": 1,
                "expected_error_code": "E_TYPE_MISMATCH",
                "targets": ["vm", "native"],
            }),
            encoding="utf-8",
        )

        cases = load_conformance_cases(root)
        assert len(cases) == 2

        def vm_runner(case):
            if case.name == "hello":
                return ("hello\n", 0, None)
            return ("", 1, "E_TYPE_MISMATCH")

        def native_runner(case):
            if case.name == "hello":
                return ("hello\n", 0, None)
            # Simulate a deliberate mismatch on native to verify fail reporting
            return ("", 0, None)

        report = run_conformance_suite(cases, {"vm": vm_runner, "native": native_runner})
        assert report["total"] == 4
        assert report["passed"] == 3
        assert report["failed"] == 1
        failed_items = [r for r in report["results"] if not r["passed"]]
        assert len(failed_items) == 1
        assert failed_items[0]["name"] == "bad_type"
        assert failed_items[0]["target"] == "native"


if __name__ == "__main__":
    test_conformance_harness_loads_and_reports_pass_fail()
    print("WHISP-005 PASS: conformance fixture harness verified pass/fail reporting.")
