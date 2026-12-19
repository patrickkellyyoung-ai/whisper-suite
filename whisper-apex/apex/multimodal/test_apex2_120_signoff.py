"""Behavioral tests for the v2 release sign-off auditor."""
from pathlib import Path
from v2_signoff import audit_release, write_report


def test_audit_reports_real_package_version_gap_and_writes_json():
    root = Path(__file__).resolve().parents[2]
    report = audit_release(root)
    assert report["release"] == "2.0.0"
    metadata = next(check for check in report["checks"] if check["name"] == "package_metadata")
    assert metadata["status"] == "FAIL"
    assert "1.0.0" in metadata["detail"]
    assert report["status"] == "NOT_READY"
    assert report["tests"]["status"] == "NOT_RUN"
    target = write_report(report, root / "reports" / "v2_signoff.json")
    assert '"status": "NOT_READY"' in target.read_text(encoding="utf-8")


def test_missing_component_is_named_in_audit():
    fake_root = Path(__file__).resolve().parents[2] / "reports" / "__nonexistent_fixture__"
    report = audit_release(fake_root)
    components = next(check for check in report["checks"] if check["name"] == "v2_components")
    assert components["status"] == "FAIL"
    assert "tts_engine.py" in components["detail"]
