"""Tests for the ATLAS v3 server health watchdog & restart helper (APEX2-081-R2)."""

import os
import sys
import threading

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "apex", "atlas_v3"))

import atlas_watchdog as aw  # noqa: E402


def _health(**overrides):
    body = {
        "status": "ok",
        "model": "qwen2.5-7b-q4_k",
        "port": 18950,
        "uptime_s": 42.0,
        "vram_used_mb": 4200.0,
        "vram_total_mb": 8192.0,
        "queue_depth": 0,
    }
    body.update(overrides)
    return body


class FakeClock:
    def __init__(self, start=1000.0):
        self.t = start

    def __call__(self):
        return self.t

    def advance(self, seconds):
        self.t += seconds


class QueueProbe:
    def __init__(self, items):
        self.items = list(items)
        self.calls = []

    def __call__(self, endpoint):
        self.calls.append(endpoint)
        if not self.items:
            raise AssertionError("probe called more times than expected")
        item = self.items.pop(0)
        if isinstance(item, Exception):
            raise item
        return item


# ---- parse_health -----------------------------------------------------------

def test_parse_healthy_payload():
    r = aw.parse_health(_health(), 12.0, 5.5)
    assert r.healthy is True
    assert r.status == "ok"
    assert r.model == "qwen2.5-7b-q4_k"
    assert r.port == 18950
    assert r.uptime_s == 42.0
    assert r.vram_used_pct == pytest.approx(4200.0 * 100 / 8192.0)
    assert r.latency_ms == 5.5


def test_parse_degraded_payload_is_not_healthy():
    r = aw.parse_health(_health(status="overloaded"), 0.0)
    assert r.healthy is False
    assert r.status == "overloaded"


def test_parse_rejects_non_object():
    with pytest.raises(aw.HealthError, match="JSON object"):
        aw.parse_health(["ok"], 0.0)


def test_parse_rejects_unknown_status():
    with pytest.raises(aw.HealthError, match="unknown health status"):
        aw.parse_health(_health(status="zombie"), 0.0)


def test_parse_rejects_non_string_status():
    with pytest.raises(aw.HealthError, match="status"):
        aw.parse_health(_health(status=1), 0.0)


def test_parse_rejects_missing_uptime():
    body = _health()
    del body["uptime_s"]
    with pytest.raises(aw.HealthError, match="uptime_s"):
        aw.parse_health(body, 0.0)


def test_parse_rejects_bad_port():
    with pytest.raises(aw.HealthError, match="port"):
        aw.parse_health(_health(port=70000), 0.0)
    with pytest.raises(aw.HealthError, match="port"):
        aw.parse_health(_health(port=True), 0.0)


def test_parse_rejects_vram_over_total():
    with pytest.raises(aw.HealthError, match="vram_used_mb"):
        aw.parse_health(_health(vram_used_mb=9000.0, vram_total_mb=8192.0), 0.0)


def test_parse_rejects_negative_queue_depth():
    with pytest.raises(aw.HealthError, match="queue_depth"):
        aw.parse_health(_health(queue_depth=-1), 0.0)


def test_parse_rejects_nan_uptime():
    with pytest.raises(aw.HealthError):
        aw.parse_health(_health(uptime_s=float("nan")), 0.0)


# ---- ServerWatchdog state machine ------------------------------------------

def test_initial_state_unknown():
    w = aw.ServerWatchdog(QueueProbe([]))
    assert w.state == aw.STATE_UNKNOWN
    assert w.status()["healthy"] is False


def test_healthy_requires_success_threshold():
    w = aw.ServerWatchdog(QueueProbe([_health(), _health()]), success_threshold=2)
    r1 = w.check_once()
    assert r1.ok and r1.state == aw.STATE_UNKNOWN
    r2 = w.check_once()
    assert r2.state == aw.STATE_HEALTHY
    assert w.status()["healthy"] is True
    assert w.status()["consecutive_successes"] == 2


def test_transient_failure_marks_degraded_then_down():
    probe = QueueProbe([
        _health(), _health(),
        ConnectionError("blip"),
        ConnectionError("blip2"),
        TimeoutError("blip3"),
    ])
    w = aw.ServerWatchdog(probe, failure_threshold=3, success_threshold=2)
    w.check_once(); w.check_once()
    assert w.state == aw.STATE_HEALTHY
    assert w.check_once().state == aw.STATE_DEGRADED
    assert w.check_once().state == aw.STATE_DEGRADED
    r = w.check_once()
    assert r.state == aw.STATE_DOWN
    assert "TimeoutError" in w.status()["last_error"]
    assert w.status()["consecutive_failures"] == 3


def test_degraded_payload_sets_degraded_without_counting_failure():
    w = aw.ServerWatchdog(QueueProbe([_health(status="loading")]))
    r = w.check_once()
    assert r.ok is False
    assert r.state == aw.STATE_DEGRADED
    assert w.status()["last_error"] == "status=loading"


def test_healthy_probe_clears_failures_and_degrades_back_after_two():
    probe = QueueProbe([_health(), _health(), ConnectionError("x"), _health()])
    w = aw.ServerWatchdog(probe, failure_threshold=3, success_threshold=2)
    w.check_once(); w.check_once()
    w.check_once()
    assert w.state == aw.STATE_DEGRADED
    # a single healthy probe after a failure is not yet enough to be HEALTHY
    r = w.check_once()
    assert r.ok and r.state == aw.STATE_DEGRADED
    assert w.status()["consecutive_failures"] == 0


def test_invalid_payload_is_a_failed_check():
    w = aw.ServerWatchdog(QueueProbe([_health(status="weird")]), failure_threshold=1)
    r = w.check_once()
    assert r.ok is False
    assert r.state == aw.STATE_DOWN
    assert "HealthError" in r.detail or "unknown health status" in r.detail


def test_probe_receives_default_endpoint():
    probe = QueueProbe([_health()])
    w = aw.ServerWatchdog(probe)
    w.check_once()
    assert probe.calls == [aw.DEFAULT_ENDPOINT]


def test_history_is_bounded():
    probe = QueueProbe([_health() for _ in range(5)])
    w = aw.ServerWatchdog(probe, history=2, success_threshold=1)
    for _ in range(5):
        w.check_once()
    assert len(w.history) == 2


def test_bad_configuration_rejected():
    with pytest.raises(aw.WatchdogError):
        aw.ServerWatchdog(lambda e: {}, failure_threshold=0)
    with pytest.raises(aw.WatchdogError):
        aw.ServerWatchdog(lambda e: {}, history=0)
    with pytest.raises(aw.WatchdogError):
        aw.ServerWatchdog(lambda e: {}, cooldown_s=-1)


# ---- restart logic ---------------------------------------------------------

def _down_watchdog(restart, clock, **kwargs):
    probe = QueueProbe([ConnectionError("dead")])
    w = aw.ServerWatchdog(probe, restart=restart, clock=clock, failure_threshold=1, **kwargs)
    w.check_once()
    assert w.state == aw.STATE_DOWN
    return w


def test_restart_if_needed_skipped_when_healthy():
    calls = []
    w = aw.ServerWatchdog(
        QueueProbe([_health()]),
        restart=lambda: calls.append(1),
        success_threshold=1,
    )
    w.check_once()
    assert w.restart_if_needed() is None
    assert calls == []


def test_restart_if_needed_calls_handler_and_resets_state():
    calls = []
    clock = FakeClock()

    def restart():
        calls.append(clock())
        return True

    w = _down_watchdog(restart, clock)
    rec = w.restart_if_needed()
    assert rec is not None and rec.success is True
    assert calls == [1000.0]
    assert w.state == aw.STATE_UNKNOWN
    assert w.status()["total_restarts"] == 1


def test_restart_failure_keeps_down_and_records_error():
    def restart():
        raise RuntimeError("port in use")

    w = _down_watchdog(restart, FakeClock())
    rec = w.restart_if_needed()
    assert rec.success is False
    assert "port in use" in rec.detail
    assert w.state == aw.STATE_DOWN
    assert "port in use" in w.status()["last_error"]


def test_restart_handler_false_is_failure():
    w = _down_watchdog(lambda: False, FakeClock())
    rec = w.restart_if_needed()
    assert rec.success is False
    assert w.state == aw.STATE_DOWN


def test_restart_result_unhealthy_is_failure():
    w = _down_watchdog(lambda: aw.RestartResult(True, False, 1.0, 3, "timeout"), FakeClock())
    rec = w.restart_if_needed()
    assert rec.success is False
    assert rec.detail == "timeout"


def test_restart_without_handler_is_recorded_failure():
    w = _down_watchdog(None, FakeClock())
    rec = w.restart_if_needed()
    assert rec.success is False
    assert "no restart handler" in rec.detail


def test_cooldown_blocks_rapid_restart():
    clock = FakeClock()
    calls = []
    probe = QueueProbe([ConnectionError("dead")] * 4)
    w = aw.ServerWatchdog(
        probe,
        restart=lambda: calls.append(1) or True,
        clock=clock,
        failure_threshold=1,
        max_restarts=5,
        cooldown_s=30.0,
    )
    w.check_once()
    assert w.restart_if_needed() is not None
    # after a successful restart the state is UNKNOWN until the next probe
    assert w.state == aw.STATE_UNKNOWN
    w.check_once()
    assert w.restart_if_needed() is None
    assert len(calls) == 1
    clock.advance(30.0)
    w.check_once()
    assert w.restart_if_needed() is not None
    assert len(calls) == 2


def test_restart_budget_exhausted_within_window():
    clock = FakeClock()
    calls = []
    probe = QueueProbe([ConnectionError("dead")] * 4)
    w = aw.ServerWatchdog(
        probe,
        restart=lambda: calls.append(1) or True,
        clock=clock,
        failure_threshold=1,
        max_restarts=2,
        cooldown_s=0.0,
        restart_window_s=60.0,
    )
    w.check_once()
    assert w.restart_if_needed().success is True
    clock.advance(1.0)
    w.check_once()
    assert w.restart_if_needed().success is True
    clock.advance(1.0)
    w.check_once()
    rec = w.restart_if_needed()
    assert rec.success is False
    assert "budget exhausted" in rec.detail
    assert len(calls) == 2
    assert w.status()["restart_budget_remaining"] == 0
    # window slides: after 60s the budget refills
    clock.advance(61.0)
    w.check_once()
    rec = w.restart_if_needed()
    assert rec.success is True
    assert len(calls) == 3


def test_one_click_restart_bypasses_cooldown_and_works_when_healthy():
    clock = FakeClock()
    calls = []

    def restart():
        calls.append(1)
        return True

    w = aw.ServerWatchdog(
        QueueProbe([_health()]),
        restart=restart,
        clock=clock,
        success_threshold=1,
        cooldown_s=999.0,
    )
    w.check_once()
    assert w.state == aw.STATE_HEALTHY
    rec = w.one_click_restart()
    assert rec.success is True
    assert rec.reason == "manual"
    assert calls == [1]
    assert w.state == aw.STATE_UNKNOWN


def test_one_click_restart_reports_failure():
    def restart():
        raise OSError("boom")

    w = aw.ServerWatchdog(QueueProbe([]), restart=restart)
    rec = w.one_click_restart()
    assert rec.success is False
    assert "boom" in rec.detail
    assert w.state == aw.STATE_DOWN


# ---- run loop --------------------------------------------------------------

def test_run_stops_at_max_checks_and_triggers_auto_restart():
    probe = QueueProbe([ConnectionError("dead"), ConnectionError("dead"), _health()])
    clock = FakeClock()
    restarts = []
    w = aw.ServerWatchdog(
        probe,
        restart=lambda: restarts.append(1) or True,
        failure_threshold=1,
        success_threshold=1,
        clock=clock,
        cooldown_s=0.0,
    )
    sleeps = []
    stop = threading.Event()
    checks = w.run(0.25, stop, sleep=sleeps.append, max_checks=3, auto_restart=True)
    assert checks == 3
    assert sleeps == [0.25, 0.25]
    assert len(restarts) == 2
    assert w.state == aw.STATE_HEALTHY


def test_run_without_auto_restart_does_not_restart():
    probe = QueueProbe([ConnectionError("dead")])
    restarts = []
    w = aw.ServerWatchdog(probe, restart=lambda: restarts.append(1), failure_threshold=1)
    checks = w.run(0.1, threading.Event(), sleep=lambda s: None, max_checks=1, auto_restart=False)
    assert checks == 1
    assert restarts == []
    assert w.state == aw.STATE_DOWN


def test_run_exits_immediately_when_stop_set():
    w = aw.ServerWatchdog(QueueProbe([]))
    stop = threading.Event()
    stop.set()
    assert w.run(1.0, stop) == 0


def test_run_rejects_bad_arguments():
    w = aw.ServerWatchdog(QueueProbe([]))
    with pytest.raises(aw.WatchdogError):
        w.run(0, threading.Event())
    with pytest.raises(aw.WatchdogError):
        w.run(1.0, threading.Event(), max_checks=0)


# ---- build_launch_command ---------------------------------------------------

def test_build_launch_command_defaults():
    cmd = aw.build_launch_command("python.exe", port=18955, model_path="C:/models/q.gguf",
                                  extra_args=("--verbose",))
    assert cmd == [
        "python.exe", "-m", "atlas.server",
        "--host", "127.0.0.1", "--port", "18955",
        "--model", "C:/models/q.gguf", "--verbose",
    ]


def test_build_launch_command_validation():
    with pytest.raises(aw.WatchdogError):
        aw.build_launch_command("python.exe", port=0)
    with pytest.raises(aw.WatchdogError):
        aw.build_launch_command("", port=18950)


# ---- RestartHelper ----------------------------------------------------------

def _helper(responses, stop=None, start=None, timeout=3.0):
    probe = QueueProbe(responses)

    class Mono:
        def __init__(self):
            self.t = 50.0

        def __call__(self):
            return self.t

        def sleep(self, s):
            self.t += s

    mono = Mono()
    events = []
    h = aw.RestartHelper(
        start=start or (lambda: events.append("start")),
        stop=stop if stop is not None else (lambda: events.append("stop")),
        probe=probe,
        health_timeout_s=timeout,
        poll_interval_s=0.5,
        clock=FakeClock(),
        monotonic=mono,
        sleep=mono.sleep,
    )
    return h, events, probe, mono


def test_restart_helper_full_cycle_after_retries():
    h, events, probe, _ = _helper([
        ConnectionError("starting"),
        _health(status="loading"),
        _health(),
    ])
    res = h.restart()
    assert res.started and res.healthy
    assert res.attempts == 3
    assert res.detail == "healthy"
    assert events == ["stop", "start"]
    assert probe.calls == [aw.DEFAULT_ENDPOINT] * 3


def test_restart_helper_times_out():
    h, events, _, _ = _helper([ConnectionError("nope")] * 50, timeout=1.0)
    res = h.restart()
    assert res.started is True
    assert res.healthy is False
    assert "health timeout" in res.detail
    assert res.attempts == 3  # t=50->50.5->51.0->51.5 crosses timeout


def test_restart_helper_stop_failure_aborts():
    def bad_stop():
        raise OSError("cannot kill")

    h, events, probe, _ = _helper([_health()], stop=bad_stop)
    res = h.restart()
    assert res.started is False
    assert "stop failed" in res.detail
    assert probe.calls == []


def test_restart_helper_start_failure_aborts():
    def bad_start():
        raise FileNotFoundError("python missing")

    h, events, probe, _ = _helper([_health()], start=bad_start)
    res = h.restart()
    assert res.started is False
    assert "start failed" in res.detail
    assert probe.calls == []


def test_restart_helper_without_probe_reports_started_only():
    events = []
    h = aw.RestartHelper(start=lambda: events.append("start"), probe=None)
    res = h.restart()
    assert res.started is True
    assert res.healthy is False
    assert events == ["start"]


def test_watchdog_uses_restart_helper_as_handler():
    clock = FakeClock()
    h, events, _, _ = _helper([_health()])
    w = aw.ServerWatchdog(
        QueueProbe([ConnectionError("dead")]),
        restart=h.restart,
        clock=clock,
        failure_threshold=1,
        cooldown_s=0.0,
    )
    w.check_once()
    rec = w.restart_if_needed()
    assert rec.success is True
    assert events == ["stop", "start"]


def test_restart_helper_validates_intervals():
    with pytest.raises(aw.WatchdogError):
        aw.RestartHelper(start=lambda: None, health_timeout_s=0)
    with pytest.raises(aw.WatchdogError):
        aw.RestartHelper(start=lambda: None, poll_interval_s=-1)


if __name__ == "__main__":
    code = pytest.main([__file__, "-p", "no:cacheprovider", "-v", *sys.argv[1:]])
    if code == 0:
        print("APEX2-081-R2 PASS")
    raise SystemExit(code)
