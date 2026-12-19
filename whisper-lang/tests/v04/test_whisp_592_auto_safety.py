"""Guard actual file changes and verify dry-run/approval/kill audit outcomes."""
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from whisper_lang.stdlib.auto_safety import ApprovalDenied, DryRun, KillSwitch, SafetyError, SafetyGuard, Stopped


def test_default_dry_run_never_changes_real_file_or_requests_approval(tmp_path):
    target = tmp_path / "owned.txt"
    target.write_text("unchanged", encoding="utf-8")
    approvals = []
    guard = SafetyGuard(approve=lambda name: approvals.append(name))
    result = guard.execute("replace owned file", lambda: target.write_text("changed", encoding="utf-8"))
    assert isinstance(result, DryRun) and not result.executed
    assert target.read_text() == "unchanged" and approvals == []
    assert [event.outcome for event in guard.events] == ["dry-run"]


def test_denial_and_explicit_approval_with_real_file(tmp_path):
    target = tmp_path / "new.txt"
    action = lambda: target.write_text("actually written", encoding="utf-8")
    for approve in (None, lambda _: False, lambda _: "yes"):
        guard = SafetyGuard(dry_run=False, approve=approve)
        with pytest.raises(SafetyError):
            guard.execute("create owned file", action)
        assert not target.exists()
        assert guard.events[-1].outcome == "denied"
    names = []
    def approve(name):
        names.append(name)
        return True
    guard = SafetyGuard(dry_run=False, approve=approve)
    assert guard.execute("create owned file", action) == len("actually written")
    assert target.read_text() == "actually written"
    assert names == ["create owned file"]
    assert [e.outcome for e in guard.events] == ["started", "completed"]


def test_marker_and_stop_during_approval_block_actions(tmp_path):
    marker = tmp_path / "STOP"
    switch = KillSwitch(marker)
    guard = SafetyGuard(dry_run=False, approve=lambda _: True, kill_switch=switch)
    marker.write_text("stop", encoding="utf-8")
    calls = []
    with pytest.raises(Stopped):
        guard.execute("blocked", lambda: calls.append(1))
    marker.unlink()
    def stop_before_execution(_):
        switch.stop()
        return True
    guard.approve = stop_before_execution
    with pytest.raises(Stopped):
        guard.execute("blocked after approval", lambda: calls.append(2))
    assert calls == []
    assert [e.outcome for e in guard.events] == ["stopped", "stopped"]


def test_action_error_is_original_and_audited_not_success():
    error = OSError("actual failure")
    def action():
        raise error
    guard = SafetyGuard(dry_run=False)
    with pytest.raises(OSError) as exc:
        guard.execute("read-only action", action, destructive=False)
    assert exc.value is error
    assert [e.outcome for e in guard.events] == ["started", "failed"]
    with pytest.raises(ApprovalDenied):
        guard.execute("not classified safe", lambda: 1)


def main():
    code = pytest.main([__file__, "-q"])
    if code == 0:
        print("WHISP-592 PASS")
    return int(code)


if __name__ == "__main__":
    raise SystemExit(main())
