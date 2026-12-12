"""APEX-143 acceptance tests: global emergency stop API and one-way latch.

Each test drives the real latch — no monkeypatched behaviour, no stubbed
transitions — and asserts the safety property the ticket exists for: a tripped
agent performs no further work until a named operator resets it with the key.
"""
from __future__ import annotations

import json
import sys
import threading
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from apex.server.estop import (  # noqa: E402
    EmergencyStop,
    EstopAPI,
    EstopError,
    EstopLatched,
)


def test_guard_passes_before_trip_and_blocks_after():
    estop = EmergencyStop(reset_key="k")
    estop.guard("tool.shell")  # clear: allowed

    state = estop.trip("operator hit the big red button", actor="kelly")
    assert state.tripped is True
    assert state.trips == 1
    assert state.reason == "operator hit the big red button"

    with pytest.raises(EstopLatched) as caught:
        estop.guard("tool.shell")
    assert caught.value.code == "ESTOP_LATCHED"
    assert caught.value.action == "tool.shell"


def test_latch_is_one_way_without_authorised_reset():
    estop = EmergencyStop(reset_key="correct-horse")

    # Nothing ordinary clears a stop: another trip, a guard failure, a timeout.
    estop.trip("halt", actor="kelly")
    with pytest.raises(EstopLatched):
        estop.guard("tool.write")
    assert estop.wait(timeout=0.01) is True
    assert estop.trip("halt again", actor="kelly").tripped is True
    assert estop.state().trips == 1, "a repeat trip must not double count"

    for bad in ("", "wrong", "correct-hors", "Correct-Horse "):
        with pytest.raises(EstopError) as caught:
            estop.reset(actor="kelly", authorization=bad)
        assert caught.value.code == "ESTOP_RESET_DENIED"
        assert estop.tripped is True, "a rejected reset must leave the stop engaged"

    state = estop.reset(actor="kelly", authorization="correct-horse")
    assert state.tripped is False
    assert state.resets == 1
    estop.guard("tool.write")  # allowed again


def test_reset_requires_a_named_actor():
    estop = EmergencyStop(reset_key="k")
    estop.trip("halt")
    with pytest.raises(EstopError) as caught:
        estop.reset(actor="   ", authorization="k")
    assert caught.value.code == "ESTOP_CONFIG"
    assert estop.tripped is True


def test_reset_key_is_mandatory_to_construct():
    for bad in ("", "   ", None):
        with pytest.raises(EstopError) as caught:
            EmergencyStop(reset_key=bad)  # type: ignore[arg-type]
        assert caught.value.code == "ESTOP_CONFIG"


def test_trip_requires_a_reason():
    estop = EmergencyStop(reset_key="k")
    with pytest.raises(EstopError) as caught:
        estop.trip("")
    assert caught.value.code == "ESTOP_CONFIG"
    assert estop.tripped is False


def test_latch_survives_a_process_restart(tmp_path):
    state_file = tmp_path / "estop_state.json"
    first = EmergencyStop(state_file, reset_key="k")
    first.trip("runaway loop", actor="kelly", scope="tools")
    assert json.loads(state_file.read_text(encoding="utf-8"))["tripped"] is True

    # A fresh object is what a restarted process sees.
    restarted = EmergencyStop(state_file, reset_key="k")
    assert restarted.tripped is True
    assert restarted.state().reason == "runaway loop"
    assert restarted.state().scope == "tools"
    with pytest.raises(EstopLatched):
        restarted.guard("tool.shell")

    restarted.reset(actor="kelly", authorization="k")
    again = EmergencyStop(state_file, reset_key="k")
    assert again.tripped is False, "a completed reset must also persist"


def test_corrupt_state_file_fails_closed(tmp_path):
    state_file = tmp_path / "estop_state.json"
    state_file.write_text("{not json at all", encoding="utf-8")

    estop = EmergencyStop(state_file, reset_key="k")
    assert estop.tripped is True, "unreadable state must never mean 'clear'"
    assert "failing closed" in estop.state().reason
    assert estop.events()[-1].kind == "corrupt_state"
    with pytest.raises(EstopLatched):
        estop.guard("tool.shell")


def test_state_file_that_is_not_an_object_fails_closed(tmp_path):
    state_file = tmp_path / "estop_state.json"
    state_file.write_text("[1, 2, 3]", encoding="utf-8")
    estop = EmergencyStop(state_file, reset_key="k")
    assert estop.tripped is True


def test_audit_trail_records_every_transition_and_denial():
    estop = EmergencyStop(reset_key="k")
    estop.trip("halt", actor="kelly")
    with pytest.raises(EstopLatched):
        estop.guard("tool.shell", actor="agent-7")
    with pytest.raises(EstopError):
        estop.reset(actor="kelly", authorization="nope")
    estop.reset(actor="kelly", authorization="k")

    kinds = [event.kind for event in estop.events()]
    assert kinds == ["trip", "denied", "reset_denied", "reset"]
    denied = estop.events()[1]
    assert denied.detail == "tool.shell"
    assert denied.actor == "agent-7"
    assert [event.seq for event in estop.events()] == [1, 2, 3, 4]


def test_audit_trail_is_bounded_and_keeps_the_newest_events():
    estop = EmergencyStop(reset_key="k", max_events=3)
    estop.trip("halt", actor="kelly")
    for _ in range(10):
        with pytest.raises(EstopLatched):
            estop.guard("tool.shell")
    events = estop.events()
    assert len(events) == 3
    assert [event.seq for event in events] == [9, 10, 11]
    assert estop.state().seq == 11


def test_trip_notifies_subscribers_and_isolates_a_broken_one():
    seen: list[bool] = []

    def good(state) -> None:
        seen.append(state.tripped)

    def broken(state) -> None:
        raise RuntimeError("subscriber exploded")

    estop = EmergencyStop(reset_key="k")
    estop.subscribe(good)
    unsubscribe_broken = estop.subscribe(broken)

    state = estop.trip("halt", actor="kelly")
    assert state.tripped is True
    assert seen == [True], "a failing subscriber must not stop the others"
    assert any("subscriber failed" in event.detail for event in estop.events())

    def failures() -> int:
        return sum("subscriber failed" in event.detail for event in estop.events())

    estop.reset(actor="kelly", authorization="k")
    unsubscribe_broken()
    before = failures()
    estop.trip("halt again", actor="kelly")
    assert seen == [True, True]
    assert failures() == before, "unsubscribe must take effect"


def test_callers_blocked_on_wait_are_released_by_a_trip():
    estop = EmergencyStop(reset_key="k")
    released = threading.Event()

    def worker() -> None:
        if estop.wait(timeout=5.0):
            released.set()

    thread = threading.Thread(target=worker, daemon=True)
    thread.start()
    assert not released.wait(0.05), "wait() must not return while the stop is clear"
    estop.trip("halt", actor="kelly")
    assert released.wait(2.0), "a trip must release every waiting worker"
    thread.join(timeout=2.0)
    assert thread.is_alive() is False


def test_concurrent_trips_latch_once_and_leave_consistent_state():
    estop = EmergencyStop(reset_key="k")
    threads_count = 12
    start = threading.Event()
    errors: list[BaseException] = []

    def racer(index: int) -> None:
        try:
            start.wait(timeout=60)
            estop.trip(f"halt-{index}", actor=f"worker-{index}")
        except BaseException as exc:  # noqa: BLE001 - surfaced below
            errors.append(exc)

    threads = [threading.Thread(target=racer, args=(i,)) for i in range(threads_count)]
    for thread in threads:
        thread.start()
    start.set()
    for thread in threads:
        thread.join(timeout=60)

    assert not errors
    assert all(thread.is_alive() is False for thread in threads)
    state = estop.state()
    assert state.tripped is True
    assert state.trips == 1
    trip_events = [event for event in estop.events() if event.kind == "trip"]
    assert len(trip_events) == 1, "exactly one thread wins the latch"


def test_ensure_clear_returns_the_state_it_authorised_under():
    estop = EmergencyStop(reset_key="k")
    state = estop.ensure_clear("tool.shell")
    assert state.tripped is False
    estop.trip("halt")
    with pytest.raises(EstopLatched):
        estop.ensure_clear("tool.shell")


def test_api_routes_drive_the_real_latch():
    estop = EmergencyStop(reset_key="ops-key")
    api = EstopAPI(estop)

    code, body = api.handle("GET", "/estop/status")
    assert code == 200 and body["state"]["tripped"] is False

    code, body = api.handle("POST", "/estop/trip",
                            {"reason": "unsafe command", "actor": "ui", "scope": "tools"})
    assert code == 200
    assert body["state"]["tripped"] is True
    assert body["state"]["reason"] == "unsafe command"
    with pytest.raises(EstopLatched):
        estop.guard("tool.shell")

    code, body = api.handle("POST", "/estop/trip", {})
    assert code == 400 and body["error"] == "ESTOP_CONFIG"

    code, body = api.handle("POST", "/estop/reset",
                            {"actor": "kelly", "authorization": "guess"})
    assert code == 403 and body["error"] == "ESTOP_RESET_DENIED"
    assert estop.tripped is True

    code, body = api.handle("POST", "/estop/reset?ui=1",
                            {"actor": "kelly", "authorization": "ops-key"})
    assert code == 200 and body["state"]["tripped"] is False

    code, body = api.handle("GET", "/estop/events")
    assert code == 200
    assert [event["kind"] for event in body["events"]] == [
        "trip", "denied", "reset_denied", "reset"]

    assert api.handle("DELETE", "/estop/trip")[0] == 405
    assert api.handle("GET", "/nope")[0] == 404


def test_module_selftest_reports_ok(capsys):
    from apex.server import estop as module

    assert module.main() == 0
    assert "APEX_143_OK" in capsys.readouterr().out


if __name__ == "__main__":
    rc = pytest.main([__file__, "-v", "-s"])
    if rc == 0:
        print("APEX_143 PASS: a trip latches globally and blocks guarded work, survives "
              "restart, fails closed on corrupt state, and only an authorised named "
              "operator reset clears it")
        print("APEX_143_OK")
    raise SystemExit(rc)
