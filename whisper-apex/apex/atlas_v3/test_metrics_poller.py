"""Tests for the ATLAS v3 metrics poller (APEX2-066)."""

import os
import sys
import threading

import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import metrics_poller as mp  # noqa: E402


def _body(**overrides):
    body = {
        "tokens_per_s": 18.4,
        "ttft_ms": 412.0,
        "vram_used_mb": 6200.0,
        "vram_total_mb": 8192.0,
        "kv_hit_pct": 73.5,
    }
    body.update(overrides)
    return body


class Clock:
    def __init__(self):
        self.t = 1000.0

    def __call__(self):
        self.t += 1.0
        return self.t


def _poller(bodies, history=120):
    queue = list(bodies)

    def fetch(path):
        assert path == mp.ENDPOINT_PATH
        item = queue.pop(0)
        if isinstance(item, Exception):
            raise item
        return item

    return mp.MetricsPoller(fetch, history=history, clock=Clock())


def test_parse_valid_payload():
    s = mp.parse_metrics(_body(), 5.0)
    assert s.tokens_per_s == 18.4
    assert s.ttft_ms == 412.0
    assert s.kv_hit_pct == 73.5
    assert s.timestamp == 5.0


def test_vram_used_percentage():
    s = mp.parse_metrics(_body(), 0.0)
    assert s.vram_used_pct == pytest.approx(6200.0 * 100 / 8192.0)


def test_missing_field_rejected():
    body = _body()
    del body["ttft_ms"]
    with pytest.raises(mp.MetricsError, match="ttft_ms"):
        mp.parse_metrics(body, 0.0)


def test_non_numeric_field_rejected():
    with pytest.raises(mp.MetricsError):
        mp.parse_metrics(_body(tokens_per_s="fast"), 0.0)


def test_boolean_is_not_a_number():
    with pytest.raises(mp.MetricsError):
        mp.parse_metrics(_body(kv_hit_pct=True), 0.0)


def test_nan_rejected():
    with pytest.raises(mp.MetricsError):
        mp.parse_metrics(_body(tokens_per_s=float("nan")), 0.0)


def test_negative_tokens_rejected():
    with pytest.raises(mp.MetricsError):
        mp.parse_metrics(_body(tokens_per_s=-1.0), 0.0)


def test_kv_hit_above_100_rejected():
    with pytest.raises(mp.MetricsError):
        mp.parse_metrics(_body(kv_hit_pct=100.5), 0.0)


def test_vram_used_above_total_rejected():
    with pytest.raises(mp.MetricsError):
        mp.parse_metrics(_body(vram_used_mb=9000.0, vram_total_mb=8192.0), 0.0)


def test_zero_vram_total_rejected():
    with pytest.raises(mp.MetricsError):
        mp.parse_metrics(_body(vram_total_mb=0.0), 0.0)


def test_non_object_payload_rejected():
    with pytest.raises(mp.MetricsError):
        mp.parse_metrics([1, 2, 3], 0.0)


def test_poll_once_records_sample():
    p = _poller([_body()])
    s = p.poll_once()
    assert p.latest() is s
    assert len(p.snapshot()) == 1


def test_poll_once_error_is_counted_and_raised():
    p = _poller([ConnectionError("down")])
    with pytest.raises(ConnectionError):
        p.poll_once()
    assert p.error_count == 1
    assert p.latest() is None


def test_invalid_body_is_counted_not_recorded():
    p = _poller([_body(kv_hit_pct=-5.0)])
    with pytest.raises(mp.MetricsError):
        p.poll_once()
    assert p.error_count == 1
    assert p.snapshot() == []


def test_history_is_bounded():
    p = _poller([_body(tokens_per_s=float(i)) for i in range(10)], history=3)
    for _ in range(10):
        p.poll_once()
    window = p.snapshot()
    assert len(window) == 3
    assert [s.tokens_per_s for s in window] == [7.0, 8.0, 9.0]


def test_history_must_be_positive():
    with pytest.raises(ValueError):
        mp.MetricsPoller(lambda p: _body(), history=0)


def test_summary_empty_is_empty_dict():
    assert _poller([]).summary() == {}


def test_summary_reports_mean_and_latest_vram():
    p = _poller([
        _body(tokens_per_s=10.0, kv_hit_pct=50.0, vram_used_mb=1000.0),
        _body(tokens_per_s=30.0, kv_hit_pct=70.0, vram_used_mb=2000.0),
    ])
    p.poll_once()
    p.poll_once()
    summary = p.summary()
    assert summary["samples"] == 2.0
    assert summary["tokens_per_s_mean"] == pytest.approx(20.0)
    assert summary["kv_hit_pct_mean"] == pytest.approx(60.0)
    assert summary["vram_used_mb"] == 2000.0


def test_summary_ttft_p95_nearest_rank():
    bodies = [_body(ttft_ms=float(v)) for v in range(1, 21)]
    p = _poller(bodies)
    for _ in bodies:
        p.poll_once()
    assert p.summary()["ttft_ms_p95"] == 19.0


def test_run_polls_until_max_and_survives_errors():
    bodies = [_body(), ConnectionError("blip"), _body()]
    p = _poller(bodies)
    stop = threading.Event()
    sleeps = []
    attempts = p.run(0.5, stop, sleep=sleeps.append, max_polls=3)
    assert attempts == 3
    assert p.error_count == 1
    assert len(p.snapshot()) == 2
    assert sleeps == [0.5, 0.5]


def test_run_stops_when_event_already_set():
    p = _poller([_body()])
    stop = threading.Event()
    stop.set()
    assert p.run(1.0, stop, sleep=lambda s: None) == 0


def test_run_rejects_non_positive_interval():
    p = _poller([])
    with pytest.raises(ValueError):
        p.run(0, threading.Event())


def test_run_stops_when_event_set_during_sleep():
    p = _poller([_body(), _body(), _body()])
    stop = threading.Event()

    def sleep_then_stop(_):
        stop.set()

    attempts = p.run(0.1, stop, sleep=sleep_then_stop)
    assert attempts == 1
    assert len(p.snapshot()) == 1


if __name__ == "__main__":
    code = pytest.main([__file__, "-p", "no:cacheprovider", "-v", *sys.argv[1:]])
    if code == 0:
        print("APEX2-066-R2 PASS")
    raise SystemExit(code)
