# APEX-064: test execution & structured parser tests.
#
# Acceptance: surfaces failed and skipped tests accurately. Runs REAL
# pytest (JUnit XML), REAL cargo test, and npm-summary parsing against
# synthetic suites with known pass/fail/skip/error counts.
#
# Run: python tests/test_apex_064_test_runner.py
from __future__ import annotations

import shutil
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from apex.coding.test_runner import (  # noqa: E402
    parse_cargo_output,
    parse_npm_output,
    run_all,
    run_cargo,
    run_pytest,
)


def write(root: Path, rel: str, text: str) -> None:
    p = root / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(text, encoding="utf-8")


PY_SUITE = '''
import pytest

def test_pass_one():
    assert 1 + 1 == 2

def test_pass_two():
    assert "a".upper() == "A"

def test_fail_one():
    assert 1 == 2, "one is not two"

@pytest.mark.skip(reason="not today")
def test_skip_me():
    assert False

@pytest.fixture
def boom():
    raise RuntimeError("fixture exploded")

def test_error_case(boom):
    assert boom
'''


# --------------------------------------------------------------------------
def test_pytest_counts_and_failure_details_exact():
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
        root = Path(td)
        write(root, "test_mixed.py", PY_SUITE)
        report = run_pytest(root, timeout=300)
        counts = report.counts
        assert counts == {"passed": 2, "failed": 1, "skipped": 1, "error": 1, "total": 5}, counts
        assert report.exit_code != 0 and not report.ok

        by_name = {c.name: c for c in report.cases}
        failed = [c for c in report.cases if c.status == "failed"]
        assert len(failed) == 1 and failed[0].name.endswith("test_fail_one")
        assert "one is not two" in failed[0].message or "one is not two" in failed[0].traceback
        skipped = [c for c in report.cases if c.status == "skipped"]
        assert len(skipped) == 1 and "not today" in (skipped[0].message + skipped[0].traceback)
        errored = [c for c in report.cases if c.status == "error"]
        assert len(errored) == 1 and "fixture exploded" in (errored[0].message + errored[0].traceback)
        assert report.duration_s > 0


def test_pytest_all_pass_and_no_tests():
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
        root = Path(td)
        write(root, "test_ok.py", "def test_a():\n    assert True\n\ndef test_b():\n    assert 2 == 2\n")
        report = run_pytest(root, timeout=300)
        assert report.ok and report.counts == {"passed": 2, "failed": 0, "skipped": 0,
                                                "error": 0, "total": 2}, report.to_dict()

    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
        report = run_pytest(td, timeout=300)  # no tests collected (exit 5)
        assert report.counts["total"] == 0 and report.exit_code == 5


def test_cargo_counts_exact():
    if shutil.which("cargo") is None:
        return
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
        root = Path(td)
        write(root, "Cargo.toml", '[package]\nname = "tiny"\nversion = "0.1.0"\nedition = "2021"\n')
        write(root, "src/lib.rs",
              "pub fn one() -> i32 { 1 }\n\n"
              "#[cfg(test)]\nmod tests {\n"
              "    #[test] fn ok_a() { assert_eq!(super::one(), 1); }\n"
              "    #[test] fn ok_b() { assert!(true); }\n"
              "    #[test] fn bad() { assert_eq!(1, 2); }\n"
              "    #[test] #[ignore] fn later() { assert!(false); }\n}\n")
        report = run_cargo(root, timeout=900)
        counts = report.counts
        assert counts["passed"] == 2 and counts["failed"] == 1 and counts["skipped"] == 1, counts
        failed = [c for c in report.cases if c.status == "failed"]
        assert len(failed) == 1 and failed[0].name.endswith("bad"), report.cases
        assert not report.ok


def test_npm_summary_parsing():
    jest = ("PASS src/a.test.js\nTests:       3 passed, 1 failed, 1 skipped, 5 total\n")
    cases = parse_npm_output(jest, 1)
    statuses = [c.status for c in cases]
    assert statuses.count("passed") == 3 and statuses.count("failed") == 1 and statuses.count("skipped") == 1

    plain_ok = parse_npm_output("all good\n", 0)
    assert len(plain_ok) == 1 and plain_ok[0].status == "passed"
    plain_bad = parse_npm_output("boom\n", 2)
    assert len(plain_bad) == 1 and plain_bad[0].status == "failed"


def test_cargo_output_parser_pure():
    sample = ("running 3 tests\ntest a::one ... ok\ntest a::two ... FAILED\n"
              "test a::three ... ignored\n\nfailures:\n    a::two\n\ntest result: FAILED. 1 passed\n")
    cases = parse_cargo_output(sample)
    assert [(c.name, c.status) for c in cases] == [
        ("a::one", "passed"), ("a::two", "failed"), ("a::three", "skipped")]
    assert cases[1].traceback  # failures section attached


def test_run_all_aggregate():
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
        root = Path(td)
        write(root, "test_mixed.py", PY_SUITE)
        result = run_all(root, timeout=600)
        assert result["totals"] == {"passed": 2, "failed": 1, "skipped": 1,
                                     "error": 1, "total": 5}, result["totals"]
        assert result["ok"] is False  # failing suite surfaces, never hidden
        assert len(result["runs"]) == 1 and result["runs"][0]["runner"] == "pytest"


test_pytest_counts_and_failure_details_exact()
test_pytest_all_pass_and_no_tests()
test_cargo_counts_exact()
test_npm_summary_parsing()
test_cargo_output_parser_pure()
test_run_all_aggregate()

print("APEX-064 PASS: structured runner surfaces exact passed/failed/skipped/error counts + tracebacks (pytest JUnit, cargo, npm)")
print("APEX064_TEST_RUNNER_OK")
