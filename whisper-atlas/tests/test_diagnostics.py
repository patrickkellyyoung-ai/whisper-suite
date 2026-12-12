import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from atlas.diagnostics import (  # noqa: E402
    ESTIMATED, MEASURED, UNAVAILABLE, DiagnosticsCollector, probe_ram, probe_vram,
)


def test_collect_metric():
    c = DiagnosticsCollector()
    c.collect_metric("test_metric", 10)
    assert c.get_metrics()["test_metric"] == 10


def test_clear_metrics():
    c = DiagnosticsCollector()
    c.collect_metric("test_metric", 10)
    c.clear_metrics()
    assert c.get_metrics() == {}


def test_lifecycle_events_update_counters(tmp_path):
    model = tmp_path / "m.gguf"
    model.write_bytes(b"x" * 1000)
    c = DiagnosticsCollector()

    c.on_model_loaded("m1", model)
    c.on_session_opened("s1", "m1")
    c.on_session_opened("s2", "m1")
    c.on_request_queued()
    c.on_request_queued()
    c.on_request_dequeued()
    c.on_tokens_generated(42)
    c.on_tokens_generated(8)

    snap = c.snapshot(ram_probe=lambda: probe_ram(), vram_probe=lambda: probe_vram(lambda: ""))
    assert snap["counters"]["loaded_models"]["value"] == 1
    assert snap["counters"]["active_sessions"]["value"] == 2
    assert snap["counters"]["queued_requests"]["value"] == 1
    assert snap["counters"]["tokens_generated"]["value"] == 50
    assert snap["models"]["m1"]["active_sessions"] == 2

    c.on_session_closed("s1", "m1")
    c.on_model_unloaded("m1")
    snap2 = c.snapshot(ram_probe=lambda: probe_ram(), vram_probe=lambda: probe_vram(lambda: ""))
    assert snap2["counters"]["loaded_models"]["value"] == 0
    assert snap2["counters"]["active_sessions"]["value"] == 1
    assert snap2["models"] == {}


def test_dequeue_never_goes_negative():
    c = DiagnosticsCollector()
    c.on_request_dequeued()
    assert c.snapshot(ram_probe=lambda: probe_ram(), vram_probe=lambda: probe_vram(lambda: ""))[
        "counters"]["queued_requests"]["value"] == 0


def test_negative_tokens_rejected():
    with pytest.raises(ValueError) as exc:
        DiagnosticsCollector().on_tokens_generated(-1)


    assert isinstance(exc.value, ValueError)
def test_model_memory_is_tagged_estimated_not_measured(tmp_path):
    model = tmp_path / "m.gguf"
    model.write_bytes(b"x" * 2048)
    c = DiagnosticsCollector()
    c.on_model_loaded("m1", model)
    snap = c.snapshot(ram_probe=lambda: probe_ram(), vram_probe=lambda: probe_vram(lambda: ""))
    est = snap["models"]["m1"]["resident_bytes_estimate"]
    assert est["source"] == ESTIMATED
    assert est["value"] == 2048


def test_ram_is_measured_and_real():
    ram = probe_ram()
    assert ram.source == MEASURED
    assert ram.value["total"] > 0
    assert 0 <= ram.value["available"] <= ram.value["total"]


def test_vram_parsed_from_nvidia_smi_output():
    fake_out = "0, NVIDIA GeForce RTX 3050, 6144, 422\n1, NVIDIA GeForce RTX 3050, 6144, 5557\n"
    v = probe_vram(lambda: fake_out)
    assert v.source == MEASURED
    assert v.value[1] == {"index": 1, "name": "NVIDIA GeForce RTX 3050", "total_mib": 6144, "used_mib": 5557}


def test_vram_failure_reports_unavailable_not_zero():
    def boom():
        raise FileNotFoundError("nvidia-smi not on PATH")
    v = probe_vram(boom)
    assert v.source == UNAVAILABLE
    assert v.value is None


def test_real_nvidia_smi_probe_runs():
    v = probe_vram()
    # Either real measured GPUs, or an explicit UNAVAILABLE. Never a silent zero.
    assert v.source in (MEASURED, UNAVAILABLE)
    if v.source == MEASURED:
        assert all(g["total_mib"] > 0 for g in v.value)


if __name__ == "__main__":
    # Lets runner_cli.py `units` execute the real pytest suite when run as a script.
    raise SystemExit(pytest.main([__file__, "-v"]))
