"""ATLAS v3 integration tests: hot-swap, metrics, cancel (APEX2-086).

These exercise the real ATLAS v3 modules together:
* ``hotswap_ctrl.HotSwapController``  - zero-restart model swap
* ``metrics_poller.MetricsPoller``    - /v1/atlas/metrics ingestion
* ``queue_monitor.QueueMonitor``      - shared-server slot/queue monitoring
* ``kv_inspector.KVInspector``        - prefix-cache inspection and flush

Cancel is tested as the hot-swap controller defines it: a request that aborts
while it holds a model reference must still release that reference, so a
retired model is freed once its last request ends.
"""

import os
import sys
import threading

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
PROJECT_ATLAS = r"C:\Users\Kelly\Desktop\Projects\whisper_apex\apex\atlas_v3"
for path in (HERE, PROJECT_ATLAS):
    if path not in sys.path:
        sys.path.insert(0, path)

import hotswap_ctrl as hs  # noqa: E402
import kv_inspector as kv  # noqa: E402
import metrics_poller as mp  # noqa: E402
import queue_monitor as qm  # noqa: E402


# ---------- helpers -------------------------------------------------------

class Model:
    def __init__(self, name):
        self.name = name


def loader_for(name, steps=(0.25, 0.5, 0.75)):
    def load(progress):
        for f in steps:
            progress(f, "loading")
        return Model(name)
    return load


def failing_loader(progress):
    progress(0.25, "loading")
    raise RuntimeError("disk read error")


def metrics_body(**kw):
    body = {"tokens_per_s": 21.0, "ttft_ms": 300.0, "vram_used_mb": 5000.0,
            "vram_total_mb": 8192.0, "kv_hit_pct": 64.0}
    body.update(kw)
    return body


class Clock:
    def __init__(self):
        self.t = 0.0

    def __call__(self):
        self.t += 1.0
        return self.t


# ---------- hot-swap ------------------------------------------------------

def test_swap_replaces_active_model():
    ctrl = hs.HotSwapController(Model("old"), "old")
    rec = ctrl.swap("new", loader_for("new"))
    assert rec.outcome == hs.PHASE_SWAPPED
    assert ctrl.active_label == "new"


def test_swap_progress_never_decreases_and_ends_at_one():
    ctrl = hs.HotSwapController(Model("old"), "old")
    seen = []
    ctrl.swap("new", loader_for("new"), progress=lambda f, p: seen.append(f))
    assert seen == sorted(seen)
    assert seen[-1] == 1.0


def test_failed_load_rolls_back_and_keeps_old_model():
    ctrl = hs.HotSwapController(Model("old"), "old")
    rec = ctrl.swap("bad", failing_loader)
    assert rec.outcome == hs.PHASE_ROLLED_BACK
    assert "disk read error" in rec.error
    assert ctrl.active_label == "old"


def test_failed_swap_progress_stops_at_last_reached_fraction():
    ctrl = hs.HotSwapController(Model("old"), "old")
    rec = ctrl.swap("bad", failing_loader)
    assert rec.progress_trail[-1] == pytest.approx(0.25)


def test_swap_history_records_each_attempt():
    ctrl = hs.HotSwapController(Model("old"), "old")
    ctrl.swap("a", loader_for("a"))
    ctrl.swap("b", failing_loader)
    labels = [r.label for r in ctrl.history]
    assert labels == ["a", "b"]


def test_in_flight_request_finishes_on_old_model():
    ctrl = hs.HotSwapController(Model("old"), "old")
    with ctrl.acquire() as model:
        ctrl.swap("new", loader_for("new"))
        assert model.name == "old"
        assert ctrl.active_label == "new"
    assert "old" in ctrl.released_labels


def test_new_request_after_swap_uses_new_model():
    ctrl = hs.HotSwapController(Model("old"), "old")
    ctrl.swap("new", loader_for("new"))
    with ctrl.acquire() as model:
        assert model.name == "new"


# ---------- cancel --------------------------------------------------------

def test_cancelled_request_releases_reference():
    ctrl = hs.HotSwapController(Model("old"), "old")
    ctrl.swap("new", loader_for("new"))
    with pytest.raises(RuntimeError):
        with ctrl.acquire():
            raise RuntimeError("client disconnected")
    assert "old" in ctrl.released_labels


def test_cancel_mid_stream_does_not_leak_old_model():
    ctrl = hs.HotSwapController(Model("old"), "old")
    started = threading.Event()
    cancel = threading.Event()

    def request():
        with ctrl.acquire():
            started.set()
            cancel.wait(2.0)
            raise KeyboardInterrupt  # simulated cancel signal
    t = threading.Thread(target=lambda: _swallow(request))
    t.start()
    started.wait(2.0)
    ctrl.swap("new", loader_for("new"))
    cancel.set()
    t.join(2.0)
    assert "old" in ctrl.released_labels


def _swallow(fn):
    try:
        fn()
    except BaseException:
        pass


# ---------- metrics feeding queue + kv ------------------------------------

def test_metrics_poller_ingests_live_shape():
    poller = mp.MetricsPoller(lambda path: metrics_body(), clock=Clock())
    s = poller.poll_once()
    assert s.tokens_per_s == 21.0
    assert poller.summary()["samples"] == 1.0


def test_queue_snapshot_from_live_style_slots():
    payload = {"slots": [{"id": 0, "is_processing": True},
                         {"id": 1, "is_processing": False}], "queue": 2}
    snap = qm.build_snapshot(payload, 1.0, avg_request_s=4.0)
    assert snap.occupancy_pct == pytest.approx(50.0)
    assert snap.est_wait_s == pytest.approx(4.0)


def test_swap_then_metrics_then_kv_flush_flow():
    ctrl = hs.HotSwapController(Model("old"), "old")
    ctrl.swap("new", loader_for("new"))
    poller = mp.MetricsPoller(lambda p: metrics_body(kv_hit_pct=80.0), clock=Clock())
    poller.poll_once()
    assert poller.latest().kv_hit_pct == 80.0

    class Store:
        def __init__(self):
            self.items = {"k1": kv.PrefixEntry("k1", 10, 512, 2, 0.0)}

        def entries(self):
            return list(self.items.values())

        def drop(self, key):
            return self.items.pop(key).bytes_used

    store = Store()
    inspector = kv.KVInspector(store, lambda: 100.0)
    result = inspector.flush(kv.CONFIRM_TOKEN)
    assert result.freed_bytes == 512
    assert store.items == {}


def test_queue_monitor_alerts_while_metrics_stream():
    monitor = qm.QueueMonitor(depth_threshold=2, sustain_polls=2)
    alerts = []
    for depth in (3, 3):
        payload = {"slots": [{"id": 0, "is_processing": True}], "queue": depth}
        alert = monitor.observe(qm.build_snapshot(payload, 0.0))
        if alert:
            alerts.append(alert)
    assert len(alerts) == 1


if __name__ == "__main__":
    code = pytest.main([__file__, "-p", "no:cacheprovider", "-v", *sys.argv[1:]])
    if code == 0:
        print("APEX2-086-R2 PASS")
    raise SystemExit(code)
