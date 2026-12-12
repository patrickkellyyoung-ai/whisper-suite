"""APEX-145 acceptance tests: human pause & manual takeover API."""

import pytest

from apex.server.takeover import (
    STATE_MANUAL,
    STATE_PAUSED,
    STATE_RUNNING,
    TakeoverController,
    TakeoverError,
    handle,
)


def make_controller(clock=None):
    clock = clock if clock is not None else [1000.0]
    return TakeoverController(now_fn=lambda: clock[0]), clock


def test_full_pause_takeover_resume_cycle():
    ctl, _ = make_controller()
    assert ctl.state == STATE_RUNNING
    entry = ctl.pause("kelly", "review")
    assert entry.from_state == STATE_RUNNING and entry.to_state == STATE_PAUSED
    assert ctl.holder == "kelly"
    entry = ctl.takeover("kelly", "driving manually")
    assert entry.to_state == STATE_MANUAL
    entry = ctl.resume("kelly", "done")
    assert entry.to_state == STATE_RUNNING
    assert ctl.holder is None
    assert [e.action for e in ctl.audit_log()] == ["pause", "takeover", "resume"]
    assert [e.seq for e in ctl.audit_log()] == [1, 2, 3]


def test_direct_takeover_from_running():
    ctl, _ = make_controller()
    ctl.takeover("operator")
    assert ctl.state == STATE_MANUAL


def test_illegal_transitions_raise():
    ctl, _ = make_controller()
    with pytest.raises(TakeoverError):
        ctl.resume("kelly")  # already running
    ctl.pause("kelly")
    with pytest.raises(TakeoverError):
        ctl.pause("kelly")  # already paused
    ctl.takeover("kelly")
    with pytest.raises(TakeoverError):
        ctl.takeover("someone-else")  # already manual
    with pytest.raises(TakeoverError):
        ctl.pause("kelly")


def test_actor_required():
    ctl, _ = make_controller()
    with pytest.raises(ValueError):
        ctl.pause("")
    with pytest.raises(ValueError):
        ctl.takeover("   ")


def test_execution_gate_blocks_steps_when_not_running():
    ctl, _ = make_controller()
    ran = []
    executed, result = ctl.run_step(lambda: ran.append(1) or "ok")
    assert executed and result == "ok" and ran == [1]

    ctl.pause("kelly")
    with pytest.raises(TakeoverError):
        ctl.assert_running()
    executed, result = ctl.run_step(lambda: ran.append(2))
    assert not executed and result is None and ran == [1], "step must not execute while paused"

    ctl.resume("kelly")
    ctl.assert_running()  # no raise
    executed, _ = ctl.run_step(lambda: ran.append(3))
    assert executed and ran == [1, 3]


def test_api_status_codes():
    ctl, _ = make_controller()
    code, payload = handle(ctl, "GET", "/status")
    assert code == 200 and payload["state"] == STATE_RUNNING

    code, payload = handle(ctl, "POST", "/pause", {"actor": "kelly", "reason": "check"})
    assert code == 200 and payload["status"]["state"] == STATE_PAUSED

    code, payload = handle(ctl, "POST", "/pause", {"actor": "kelly"})
    assert code == 409 and payload["state"] == STATE_PAUSED

    code, _ = handle(ctl, "POST", "/takeover", {})
    assert code == 400

    code, _ = handle(ctl, "GET", "/pause")
    assert code == 405

    code, _ = handle(ctl, "POST", "/explode", {"actor": "kelly"})
    assert code == 404

    code, payload = handle(ctl, "POST", "/takeover", {"actor": "kelly"})
    assert code == 200 and payload["status"]["state"] == STATE_MANUAL


def test_audit_timestamps_use_injected_clock():
    clock = [500.0]
    ctl, _ = make_controller(clock)
    ctl.pause("kelly")
    clock[0] = 512.5
    ctl.resume("kelly")
    stamps = [e.timestamp for e in ctl.audit_log()]
    assert stamps == [500.0, 512.5]


def test_snapshot_restore_round_trip():
    ctl, _ = make_controller()
    ctl.pause("kelly", "hold")
    snap = ctl.snapshot()
    restored, _ = make_controller()
    restored.restore(snap)
    assert restored.state == STATE_PAUSED
    assert restored.holder == "kelly"
    assert [e.action for e in restored.audit_log()] == ["pause"]
    restored.resume("kelly")
    assert restored.state == STATE_RUNNING
    assert [e.seq for e in restored.audit_log()] == [1, 2]


def test_restore_rejects_unknown_state():
    ctl, _ = make_controller()
    with pytest.raises(ValueError):
        ctl.restore({"state": "EXPLODED", "holder": None, "seq": 0, "log": []})
