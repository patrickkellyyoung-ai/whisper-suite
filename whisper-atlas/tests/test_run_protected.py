"""Tests for tests/run_protected.py (ATLAS-012).

Every test drives the real wrapper as a subprocess or via its public functions
against throwaway fixture projects. Run directly for the pass token:

    python tests/test_run_protected.py   ->  ATLAS_012_RUN_PROTECTED PASS
"""
import importlib.util
import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

WRAPPER = Path(__file__).resolve().parent / "run_protected.py"

_spec = importlib.util.spec_from_file_location("run_protected_under_test", str(WRAPPER))
rp = importlib.util.module_from_spec(_spec)
sys.modules["run_protected_under_test"] = rp
_spec.loader.exec_module(rp)

GOOD_TEST = "def test_add():\n    assert 2 + 2 == 4\n\ndef test_upper():\n    assert 'ab'.upper() == 'AB'\n"
BAD_TEST = "def test_wrong():\n    assert 1 + 1 == 3\n"
CHEAT_TEST = "def test_nothing():\n    assert True\n"


def make_project(tmp_path, test_source=None, name="test_sample.py"):
    root = tmp_path / "proj"
    tests = root / "tests"
    tests.mkdir(parents=True)
    if test_source is not None:
        (tests / name).write_text(test_source, encoding="utf-8")
    return root, tests


def run_wrapper(root, tests, *extra, report=None):
    report = report or (root / "report.json")
    cmd = [sys.executable, str(WRAPPER), "--project-root", str(root), "--tests-dir", str(tests),
           "--report", str(report), "--exclude", "none.py", *extra]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
    return proc, report


def gate(report_path, name):
    body = json.loads(Path(report_path).read_text(encoding="utf-8"))["body"]
    return next(g for g in body["gates"] if g["gate"] == name)


def test_passing_suite_exits_zero_and_report_is_sealed(tmp_path):
    root, tests = make_project(tmp_path, GOOD_TEST)
    proc, report = run_wrapper(root, tests, "--skip-cargo")
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert "PROTECTED_OK" in proc.stdout
    data = json.loads(report.read_text(encoding="utf-8"))
    assert data["body"]["overall_ok"] is True
    assert data["body"]["schema"] == rp.SCHEMA
    assert gate(report, "pytest")["passed"] == 2
    assert gate(report, "anticheat")["scanned"] == 1
    assert rp.verify_report(data) == (True, "seal ok")


def test_deliberately_failing_test_gives_nonzero_exit(tmp_path):
    root, tests = make_project(tmp_path, BAD_TEST)
    proc, report = run_wrapper(root, tests, "--skip-cargo", "--skip-anticheat")
    assert proc.returncode == 1
    assert "PROTECTED_FAIL" in proc.stdout
    g = gate(report, "pytest")
    assert g["ok"] is False and g["failed"] >= 1
    assert json.loads(report.read_text(encoding="utf-8"))["body"]["overall_ok"] is False


def test_one_failure_among_passing_tests_still_fails(tmp_path):
    root, tests = make_project(tmp_path, GOOD_TEST + BAD_TEST)
    proc, report = run_wrapper(root, tests, "--skip-cargo", "--skip-anticheat")
    assert proc.returncode == 1
    g = gate(report, "pytest")
    assert g["passed"] == 2 and g["failed"] == 1


def test_empty_suite_is_a_failure_not_a_pass(tmp_path):
    root, tests = make_project(tmp_path, None)
    proc, report = run_wrapper(root, tests, "--skip-cargo", "--skip-anticheat")
    assert proc.returncode == 1
    assert gate(report, "pytest")["reason"] == "no tests were collected"


def test_tautology_test_fails_anticheat_even_though_pytest_passes(tmp_path):
    root, tests = make_project(tmp_path, CHEAT_TEST)
    proc, report = run_wrapper(root, tests, "--skip-cargo")
    assert proc.returncode == 1
    assert gate(report, "pytest")["ok"] is True
    ac = gate(report, "anticheat")
    assert ac["ok"] is False
    assert ac["failed_files"] == ["test_sample.py"]
    assert any(f["kind"] == "tautology" for f in ac["files"][0]["findings"])


def test_skipped_gates_are_recorded_not_hidden(tmp_path):
    root, tests = make_project(tmp_path, GOOD_TEST)
    proc, report = run_wrapper(root, tests, "--skip-cargo", "--skip-anticheat")
    assert proc.returncode == 0
    body = json.loads(report.read_text(encoding="utf-8"))["body"]
    assert body["skipped_gates"] == ["cargo", "anticheat"]
    assert gate(report, "cargo")["status"] == "skipped"


def test_tampered_report_fails_verification(tmp_path):
    root, tests = make_project(tmp_path, BAD_TEST)
    proc, report = run_wrapper(root, tests, "--skip-cargo", "--skip-anticheat")
    assert proc.returncode == 1
    data = json.loads(report.read_text(encoding="utf-8"))
    data["body"]["overall_ok"] = True  # forge a pass
    report.write_text(json.dumps(data), encoding="utf-8")
    ok, why = rp.verify_report(data)
    assert ok is False and "seal mismatch" in why
    v = subprocess.run([sys.executable, str(WRAPPER), "--verify", str(report)],
                       capture_output=True, text=True, timeout=60)
    assert v.returncode == 1 and "VERIFY_FAIL" in v.stdout


def test_untouched_report_passes_cli_verify(tmp_path):
    root, tests = make_project(tmp_path, GOOD_TEST)
    _, report = run_wrapper(root, tests, "--skip-cargo", "--skip-anticheat")
    v = subprocess.run([sys.executable, str(WRAPPER), "--verify", str(report)],
                       capture_output=True, text=True, timeout=60)
    assert v.returncode == 0 and "VERIFY_OK" in v.stdout


def test_verify_rejects_malformed_reports():
    assert rp.verify_report({})[0] is False
    assert rp.verify_report({"body": {}, "seal": {"algo": "md5", "sha256": "x"}}) == (False, "unsupported seal algorithm")
    assert rp.verify_report([1, 2])[0] is False


def test_seal_is_deterministic_and_order_independent():
    a = rp.seal_body({"x": 1, "y": [1, 2]})
    b = rp.seal_body({"y": [1, 2], "x": 1})
    assert a == b
    assert rp.seal_body({"x": 2, "y": [1, 2]}) != a


def test_missing_directories_are_a_config_error(tmp_path):
    proc = subprocess.run([sys.executable, str(WRAPPER), "--project-root", str(tmp_path / "nope"),
                           "--skip-cargo"], capture_output=True, text=True, timeout=60)
    assert proc.returncode == 2
    assert "CONFIG_ERROR" in proc.stdout


def test_unloadable_anticheat_fails_closed(tmp_path):
    root, tests = make_project(tmp_path, GOOD_TEST)
    proc, report = run_wrapper(root, tests, "--skip-cargo", "--anticheat", str(tmp_path / "missing.py"))
    assert proc.returncode == 1
    ac = gate(report, "anticheat")
    assert ac["status"] == "error" and "cannot load anticheat" in ac["reason"]


def test_cargo_gate_fails_without_manifest(tmp_path):
    root, tests = make_project(tmp_path, GOOD_TEST)
    proc, report = run_wrapper(root, tests, "--skip-anticheat")
    assert proc.returncode == 1
    assert "no Cargo.toml" in gate(report, "cargo")["reason"]


needs_cargo = pytest.mark.skipif(shutil.which("cargo") is None, reason="cargo not installed")


def make_crate(root, test_body):
    (root / "src").mkdir()
    (root / "Cargo.toml").write_text(
        '[package]\nname = "tiny"\nversion = "0.1.0"\nedition = "2021"\n\n[dependencies]\n', encoding="utf-8")
    (root / "src" / "lib.rs").write_text(
        "pub fn add(a: i32, b: i32) -> i32 { a + b }\n\n#[cfg(test)]\nmod t {\n    use super::*;\n"
        "    #[test]\n    fn check() {\n" + test_body + "\n    }\n}\n", encoding="utf-8")


@needs_cargo
def test_real_cargo_pass_is_counted(tmp_path):
    root, tests = make_project(tmp_path, GOOD_TEST)
    make_crate(root, "        assert_eq!(add(2, 2), 4);")
    proc, report = run_wrapper(root, tests, "--skip-anticheat")
    assert proc.returncode == 0, proc.stdout + proc.stderr
    g = gate(report, "cargo")
    assert g["ok"] is True and g["passed"] == 1


@needs_cargo
def test_real_cargo_failure_gives_nonzero_exit(tmp_path):
    root, tests = make_project(tmp_path, GOOD_TEST)
    make_crate(root, "        assert_eq!(add(2, 2), 5);")
    proc, report = run_wrapper(root, tests, "--skip-anticheat")
    assert proc.returncode == 1
    assert gate(report, "pytest")["ok"] is True
    g = gate(report, "cargo")
    assert g["ok"] is False and g["failed"] >= 1


def main():
    code = pytest.main([str(Path(__file__).resolve()), "-q", "-p", "no:cacheprovider"])
    if code == 0:
        print("ATLAS_012_RUN_PROTECTED PASS")
    return int(code)


if __name__ == "__main__":
    sys.exit(main())
