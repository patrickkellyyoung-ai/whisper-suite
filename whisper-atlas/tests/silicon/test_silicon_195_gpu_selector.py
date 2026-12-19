"""SILICON-195 acceptance: GPU selector discovery, telemetry probes, rendering."""
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from atlas.web.gpu_selector_ui import (  # noqa: E402
    AdapterCard, cards_to_json, classify_vendor, discover_cards,
    render_dashboard_html, render_selector_html, select_adapter,
)


@pytest.fixture(scope="module")
def live_cards():
    cards, errors = discover_cards()
    return cards, errors


def test_discovery_finds_live_adapters(live_cards):
    cards, _errors = live_cards
    assert len(cards) >= 3, f"expected several live adapters, got {[c.card_id for c in cards]}"
    assert any(c.vendor == "NVIDIA" for c in cards)
    assert any(c.backend == "cpu" for c in cards)


def test_telemetry_probes_pass_on_hardware(live_cards):
    cards, _errors = live_cards
    probed = [c for c in cards if c.backend != "cpu"]
    assert probed, "no hardware adapters to probe"
    for card in probed:
        assert card.probe_ok is True, f"{card.card_id} probe failed: {card.error}"
        assert card.probe_ms is not None and card.probe_ms >= 0
        # vector_add([1,2,3,4],[10,20,30,40]) checksum = 110
        assert card.checksum == pytest.approx(110.0, abs=1e-3)


def test_selector_preferences(live_cards):
    cards, _errors = live_cards
    nvidia = select_adapter(cards, preferred_vendor="NVIDIA")
    assert nvidia is not None and nvidia.vendor == "NVIDIA"
    best = select_adapter(cards)
    assert best is not None and best.probe_ok  # default pick is a working adapter
    cpu = select_adapter(cards, preferred_backend="cpu")
    assert cpu is not None and cpu.backend == "cpu"
    # Unknown vendor falls back to the priority pick, never crashes.
    fallback = select_adapter(cards, preferred_vendor="NoSuchVendor")
    assert fallback is not None and fallback.probe_ok


def test_classify_vendor_table():
    assert classify_vendor("NVIDIA GeForce RTX 3050", "wgpu") == "NVIDIA"
    assert classify_vendor("cuda:0", "cuda") == "NVIDIA"
    assert classify_vendor("AMD Radeon RX 7800 XT", "wgpu") == "AMD"
    assert classify_vendor("Intel(R) Graphics", "wgpu") == "Intel"
    assert classify_vendor("Apple M2", "metal") == "Apple"
    assert classify_vendor("mps", "metal") == "Apple"
    assert classify_vendor("Microsoft Basic Render Driver", "wgpu") == "Microsoft"


def test_render_selector_and_cards_escape():
    evil = AdapterCard(backend="wgpu", device='Evil<script>alert(1)</script>',
                       api="Vulkan", vendor="NVIDIA", adapter_type="DiscreteGPU",
                       probe_ok=True, probe_ms=1.25, checksum=110.0)
    safe = AdapterCard(backend="cpu", device="CPU", api="NumPy", vendor="CPU",
                       probe_ok=True, probe_ms=0.1, checksum=110.0)
    selector = render_selector_html([evil, safe], selected=safe)
    assert "<script>alert(1)</script>" not in selector
    assert "&lt;script&gt;" in selector
    assert 'value="cpu:NumPy:CPU" selected' in selector

    page = render_dashboard_html([evil, safe], selected=evil)
    assert "gpu-dashboard" in page and "Evil" in page
    assert "110.0" in page or "110" in page


def test_cards_to_json_shape(live_cards):
    cards, _errors = live_cards
    payload = cards_to_json(cards)
    assert payload and all(
        {"id", "backend", "device", "api", "vendor", "probe_ok"} <= set(row)
        for row in payload)


if __name__ == "__main__":
    rc = pytest.main([__file__, "-v"])
    if rc == 0:
        print("SILICON-195 PASS: selector discovery, live telemetry probes, escaped rendering")
    raise SystemExit(rc)
