"""Tests for the ATLAS batch-queue monitor (APEX2-076)."""

import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import queue_monitor as qm  # noqa: E402


def slots(*processing):
    return [{"id": i, "is_processing": p, "n_ctx": 4096} for i, p in enumerate(processing)]


def payload(*processing, queue=0):
    return {"slots": slots(*processing), "queue": queue}


def test_parse_counts_total_and_active():
    assert qm.parse_slots(slots(True, False, True)) == (3, 2)


def test_parse_all_idle():
    assert qm.parse_slots(slots(False, False)) == (2, 0)


def test_parse_rejects_non_list():
    with pytest.raises(qm.QueueStatusError):
        qm.parse_slots("nope")


def test_parse_rejects_non_object_entry():
    with pytest.raises(qm.QueueStatusError):
        qm.parse_slots([1, 2])


def test_parse_rejects_bool_id():
    with pytest.raises(qm.QueueStatusError):
        qm.parse_slots([{"id": True, "is_processing": False}])


def test_parse_rejects_duplicate_ids():
    with pytest.raises(qm.QueueStatusError, match="duplicate"):
        qm.parse_slots([{"id": 0, "is_processing": False},
                        {"id": 0, "is_processing": True}])


def test_parse_rejects_non_boolean_processing():
    with pytest.raises(qm.QueueStatusError):
        qm.parse_slots([{"id": 0, "is_processing": 1}])


def test_snapshot_occupancy_and_idle():
    s = qm.build_snapshot(payload(True, True, False, False), 10.0)
    assert s.total_slots == 4
    assert s.active_slots == 2
    assert s.idle_slots == 2
    assert s.occupancy_pct == pytest.approx(50.0)


def test_snapshot_queue_depth_carried():
    s = qm.build_snapshot(payload(True, queue=7), 0.0)
    assert s.queue_depth == 7


def test_snapshot_wait_estimate_uses_service_time():
    s = qm.build_snapshot(payload(True, True, queue=4), 0.0, avg_request_s=8.0)
    # 4 queued * 8 s / 2 slots
    assert s.est_wait_s == pytest.approx(16.0)


def test_snapshot_no_wait_without_service_time():
    s = qm.build_snapshot(payload(True, queue=4), 0.0)
    assert s.est_wait_s is None


def test_snapshot_no_wait_when_queue_empty():
    s = qm.build_snapshot(payload(True, queue=0), 0.0, avg_request_s=8.0)
    assert s.est_wait_s is None


def test_snapshot_rejects_negative_queue():
    with pytest.raises(qm.QueueStatusError):
        qm.build_snapshot({"slots": slots(True), "queue": -1}, 0.0)


def test_snapshot_rejects_float_queue():
    with pytest.raises(qm.QueueStatusError):
        qm.build_snapshot({"slots": slots(True), "queue": 2.5}, 0.0)


def test_snapshot_rejects_zero_slots():
    with pytest.raises(qm.QueueStatusError, match="zero slots"):
        qm.build_snapshot({"slots": [], "queue": 0}, 0.0)


def test_snapshot_rejects_negative_service_time():
    with pytest.raises(ValueError):
        qm.build_snapshot(payload(True), 0.0, avg_request_s=-1.0)


def test_snapshot_rejects_non_object_payload():
    with pytest.raises(qm.QueueStatusError):
        qm.build_snapshot(["x"], 0.0)


def test_missing_queue_defaults_to_zero():
    s = qm.build_snapshot({"slots": slots(False)}, 0.0)
    assert s.queue_depth == 0


def test_monitor_rejects_bad_parameters():
    with pytest.raises(ValueError):
        qm.QueueMonitor(depth_threshold=0)
    with pytest.raises(ValueError):
        qm.QueueMonitor(sustain_polls=0)
    with pytest.raises(ValueError):
        qm.QueueMonitor(history=0)


def _obs(monitor, depth, t=0.0):
    return monitor.observe(qm.build_snapshot(payload(True, queue=depth), t))


def test_single_burst_does_not_alert():
    m = qm.QueueMonitor(depth_threshold=4, sustain_polls=3)
    assert _obs(m, 9) is None
    assert _obs(m, 0) is None
    assert m.alerting is False


def test_sustained_depth_alerts_exactly_once():
    m = qm.QueueMonitor(depth_threshold=4, sustain_polls=3)
    results = [_obs(m, 5, t=float(i)) for i in range(5)]
    fired = [r for r in results if r is not None]
    assert len(fired) == 1
    assert fired[0].kind == "queue_depth"
    assert results[2] is fired[0]
    assert m.alerting is True


def test_alert_message_names_threshold_and_depth():
    m = qm.QueueMonitor(depth_threshold=4, sustain_polls=2)
    _obs(m, 6)
    alert = _obs(m, 6, t=99.0)
    assert "queue depth >= 4" in alert.message
    assert "now 6" in alert.message
    assert alert.timestamp == 99.0


def test_alert_rearms_after_recovery():
    m = qm.QueueMonitor(depth_threshold=4, sustain_polls=2)
    _obs(m, 5)
    assert _obs(m, 5) is not None
    _obs(m, 0)
    assert m.alerting is False
    _obs(m, 5)
    assert _obs(m, 5) is not None


def test_depth_at_threshold_counts_as_breach():
    m = qm.QueueMonitor(depth_threshold=4, sustain_polls=1)
    assert _obs(m, 4) is not None


def test_history_is_bounded():
    m = qm.QueueMonitor(history=3)
    for d in range(6):
        _obs(m, d)
    assert [s.queue_depth for s in m.history()] == [3, 4, 5]


def test_peak_depth_and_mean_occupancy():
    m = qm.QueueMonitor()
    m.observe(qm.build_snapshot(payload(True, False, queue=2), 0.0))
    m.observe(qm.build_snapshot(payload(True, True, queue=9), 1.0))
    assert m.peak_depth() == 9
    assert m.mean_occupancy() == pytest.approx((50.0 + 100.0) / 2)


def test_empty_monitor_summaries_are_zero():
    m = qm.QueueMonitor()
    assert m.peak_depth() == 0
    assert m.mean_occupancy() == 0.0


def test_full_flow_burst_then_drain():
    m = qm.QueueMonitor(depth_threshold=3, sustain_polls=2, history=10)
    alerts = []
    for depth in [0, 4, 5, 6, 1, 0]:
        a = _obs(m, depth)
        if a:
            alerts.append(a)
    assert len(alerts) == 1
    assert m.peak_depth() == 6
    assert m.alerting is False


if __name__ == "__main__":
    code = pytest.main([__file__, "-p", "no:cacheprovider", "-v", *sys.argv[1:]])
    if code == 0:
        print("APEX2-076-R2 PASS")
    raise SystemExit(code)
