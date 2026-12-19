"""WHISP-107 acceptance: builtin test runner discovers test_* fns, reports pass/fail/skip, nonzero on failure."""
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from whisper_lang.tools.test_runner import discover_and_run, parse_test_file  # noqa: E402


def _project(tmp_path, body: str):
    proj = tmp_path / "proj"
    (proj / "tests").mkdir(parents=True)
    (proj / "tests" / "test_sample.wh").write_text(body, encoding="utf-8")
    return proj


GOOD = """let base = 40

fn helper():
    print("helper ran")

fn test_adds():
    assert base + 2 == 42
    print("adds ok")

fn test_skips():
    skip("not today")

fn test_also_ok():
    assert 1 + 1 == 2
"""


def test_discovery_and_execution(tmp_path):
    proj = _project(tmp_path, GOOD)
    report = discover_and_run(proj / "tests")
    by_name = {r.name: r for r in report.results}
    assert set(by_name) == {"test_adds", "test_skips", "test_also_ok"}  # helper not a test
    assert by_name["test_adds"].status == "passed"
    assert by_name["test_skips"].status == "skipped" and by_name["test_skips"].message == "not today"
    assert by_name["test_also_ok"].status == "passed"
    assert report.exit_code == 0 and report.passed
    assert all(r.duration_ms >= 0 for r in report.results)


def test_failing_test_gives_nonzero_exit(tmp_path):
    proj = _project(tmp_path, GOOD.replace("base + 2 == 42", "base + 2 == 99"))
    report = discover_and_run(proj / "tests")
    failed = [r for r in report.results if r.status in ("failed", "error")]
    assert report.exit_code == 1 and not report.passed
    assert [r.name for r in failed] == ["test_adds"]


def test_module_state_isolated_per_test(tmp_path):
    body = (
        "let counter = 0\n"
        "fn test_one():\n"
        "    counter = 99\n"
        "    assert counter == 99\n"
        "fn test_two():\n"
        "    assert counter == 0\n"
    )
    proj = _project(tmp_path, body)
    report = discover_and_run(proj / "tests")
    assert report.passed, [(r.name, r.status, r.message) for r in report.results]


def test_parse_test_file_splits_module_and_bodies():
    module_lines, tests = parse_test_file(GOOD)
    assert any("let base" in line for line in module_lines)
    assert set(tests) == {"test_adds", "test_skips", "test_also_ok"}
    assert any("assert base + 2 == 42" in line for line in tests["test_adds"])


def test_cli_test_command_end_to_end(tmp_path):
    proj = _project(tmp_path, GOOD)
    env = {**os.environ, "PYTHONPATH": str(ROOT)}
    ok = subprocess.run([sys.executable, "-m", "whisper_lang.cli.main", "test", "tests"],
                        cwd=str(proj), env=env, capture_output=True, text=True,
                        timeout=120, stdin=subprocess.DEVNULL)
    assert ok.returncode == 0, ok.stderr
    assert "PASS" in ok.stdout and "SKIP" in ok.stdout
    proj2 = _project(tmp_path / "p2", GOOD.replace("assert 1 + 1 == 2", "assert 1 + 1 == 3"))
    bad_run = subprocess.run([sys.executable, "-m", "whisper_lang.cli.main", "test", "tests"],
                             cwd=str(proj2), env=env, capture_output=True, text=True,
                             timeout=120, stdin=subprocess.DEVNULL)
    assert bad_run.returncode == 1 and "FAIL" in bad_run.stdout


if __name__ == "__main__":
    rc = pytest.main([__file__, "-v"])
    if rc == 0:
        print("PASS: test_* discovery, execution, pass/fail/skip reporting with nonzero exit on failure")
        print("WHISP-107 PASS: built-in test runner (whisper test)")
    raise SystemExit(rc)
