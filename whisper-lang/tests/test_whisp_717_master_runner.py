"""WHISP-717 acceptance: master runner discovery, parsing, dry-run, quick live leg."""
import importlib.util
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
SCRIPT = ROOT / "scripts" / "run_v1_master_checks.py"

spec = importlib.util.spec_from_file_location("run_v1_master_checks", SCRIPT)
runner = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = runner
spec.loader.exec_module(runner)


def test_crate_discovery():
    crates = runner.discover_crates(ROOT)
    names = {c.name for c in crates}
    assert names == {"whisper_core"}  # workspace manifest lists only whisper_core


def test_command_construction():
    cargo = runner.cargo_command(ROOT, release=True)
    assert cargo[1] == "test" and "--release" in cargo
    assert str(ROOT / "Cargo.toml") in cargo
    quick = runner.python_command(ROOT, quick=True)
    assert "test_whisp_101_cli.py" in " ".join(quick)
    full = runner.python_command(ROOT)
    assert "tests" in full
    targeted = runner.python_command(ROOT, ["tests/v02/test_whisp_300_datetime.py"])
    assert "test_whisp_300_datetime.py" in " ".join(targeted)


def test_summary_parsers():
    assert runner.parse_pytest_summary("3 failed, 42 passed, 1 skipped in 9s") == {
        "passed": 42, "failed": 3, "errors": 0, "skipped": 1}
    assert runner.parse_pytest_summary("no tests ran") == {
        "passed": 0, "failed": 0, "errors": 0, "skipped": 0}
    cargo_out = ("test result: ok. 17 passed; 0 failed; 0 ignored\n"
                 "test result: FAILED. 2 passed; 1 failed; 0 ignored\n")
    assert runner.parse_cargo_summary(cargo_out) == {"passed": 19, "failed": 1}


def test_dry_run_executes_nothing(tmp_path):
    report = runner.run_master(root=ROOT, dry_run=True,
                               python_targets=[str(tmp_path / "nope")])
    assert report["dry_run"] is True and report["overall_ok"] is True
    assert report["legs"]["cargo"]["status"] == "dry-run"
    assert report["legs"]["pytest"]["status"] == "dry-run"
    assert "cargo" not in str(tmp_path)


def test_quick_live_python_leg(tmp_path):
    # One fast, stable test file through the real runner (cargo dry via skip).
    report = runner.run_master(
        root=ROOT, skip_cargo=True,
        python_targets=["tests/v02/test_whisp_300_datetime.py"], timeout=600)
    leg = report["legs"]["pytest"]
    assert leg["status"] == "ok", leg["tail"]
    assert leg["summary"]["passed"] >= 10
    assert leg["summary"]["failed"] == 0
    assert report["overall_ok"] is True
    assert "whisper_core" in report["crates"] or \
        any("whisper_core" in c for c in report["crates"])


def test_main_dry_run_json_out(tmp_path, capsys):
    out = tmp_path / "report.json"
    assert runner.main(["--dry-run", "--quick", "--json-out", str(out)]) == 0
    text = capsys.readouterr().out
    assert "WHISP-717 PASS (dry-run)" in text
    saved = json.loads(out.read_text(encoding="utf-8"))
    assert saved["legs"]["pytest"]["status"] == "dry-run"
    assert "legs" in saved and "crates" in saved


def test_main_quick_live_exit_code(capsys):
    assert runner.main(["--quick", "--skip-cargo",
                       "--python-target", "tests/v02/test_whisp_300_datetime.py"]) == 0
    assert "WHISP-717 PASS" in capsys.readouterr().out


if __name__ == "__main__":
    rc = pytest.main([__file__, "-v"])
    if rc == 0:
        print("PASS: crates discovered; summaries parsed; dry-run + quick live legs work")
        print("WHISP-717 PASS: all-crates `cargo test --release` & Python `pytest` master runner")
    raise SystemExit(rc)
