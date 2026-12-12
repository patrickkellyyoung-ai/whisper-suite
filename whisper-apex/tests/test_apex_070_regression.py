"""APEX-070 acceptance: a fix that breaks an unrelated test is rejected."""
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from apex.coding.regression_check import (  # noqa: E402
    RegressionBlockedError,
    RegressionValidator,
)


def _project(tmp_path):
    proj = tmp_path / "proj"
    (proj / "tests").mkdir(parents=True)
    (proj / "tests" / "test_a.py").write_text("def test_a():\n    assert 1 + 1 == 2\n")
    (proj / "tests" / "test_b.py").write_text("def test_b():\n    assert 'x'.upper() == 'X'\n")
    return proj


def test_rejects_fix_that_breaks_unrelated_test(tmp_path):
    proj = _project(tmp_path)
    v = RegressionValidator(proj, targets=["tests"])
    baseline = tmp_path / "baseline.json"
    base = v.record_baseline(baseline)
    assert base.passed and len(base.outcomes) == 2

    # "Repair" fixes nothing in a, breaks unrelated b.
    (proj / "tests" / "test_b.py").write_text("def test_b():\n    assert 'x'.upper() == 'Y'\n")
    report = v.validate(baseline)
    assert report.ok is False and report.baseline_used is True
    assert any("test_b" in r for r in report.regressions)
    assert not any("test_a" in r for r in report.regressions)
    with pytest.raises(RegressionBlockedError) as ei:
        v.assert_completion_allowed(baseline)
    assert any("test_b" in r for r in ei.value.regressions)

    # Proper fix: both green again -> completion allowed.
    (proj / "tests" / "test_b.py").write_text("def test_b():\n    assert 'x'.upper() == 'X'\n")
    ok = v.assert_completion_allowed(baseline)
    assert ok.ok is True and ok.regressions == []


def test_no_baseline_any_failure_blocks(tmp_path):
    proj = _project(tmp_path)
    (proj / "tests" / "test_b.py").write_text("def test_b():\n    assert False\n")
    v = RegressionValidator(proj, targets=["tests"])
    report = v.validate()
    assert report.ok is False and report.baseline_used is False
    with pytest.raises(RegressionBlockedError):
        v.assert_completion_allowed()


def test_preexisting_failure_is_known_not_regression(tmp_path):
    proj = _project(tmp_path)
    (proj / "tests" / "test_b.py").write_text("def test_b():\n    assert False, 'preexisting'\n")
    v = RegressionValidator(proj, targets=["tests"])
    baseline = tmp_path / "b.json"
    v.record_baseline(baseline)
    report = v.validate(baseline)  # same failure in both runs
    assert report.ok is True
    assert report.regressions == []
    assert any("test_b" in n for n in report.known_failures)


def test_all_green_no_baseline_passes(tmp_path):
    proj = _project(tmp_path)
    v = RegressionValidator(proj, targets=["tests"])
    report = v.assert_completion_allowed()
    assert report.ok and set(report.result.outcomes.values()) == {"passed"}


if __name__ == "__main__":
    rc = pytest.main([__file__, "-v"])
    if rc == 0:
        print("PASS: fix breaking an unrelated test is rejected; clean repairs allowed")
        print("APEX-070 PASS: post-repair regression validator")
    raise SystemExit(rc)
