"""Real Chromium interactions against live HTTP, NVRTC generation and CUDA steering."""
from pathlib import Path
import sys
import threading

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pytest
import torch
from playwright.sync_api import sync_playwright, expect

from atlas.api.app import AtlasRuntimeManager, UnifiedAtlasServer
from atlas.silicon.api_perf_toggles import PerformanceController
from atlas.silicon.api_steering import SteeringController
from atlas.silicon.engine import AtlasPureSiliconEngine


@pytest.fixture(scope="module")
def browser():
    with sync_playwright() as playwright:
        chromium = playwright.chromium.launch(headless=True, args=["--disable-gpu"])
        try:
            yield chromium
        finally:
            chromium.close()


@pytest.fixture
def live_ui(tmp_path, browser):
    assert torch.cuda.is_available(), "SILICON-121 requires actual CUDA"
    engine = AtlasPureSiliconEngine(backend="cuda")

    def model(context):
        bias = torch.zeros(8, dtype=torch.float32, device="cuda:0")
        bias[((context[-1] if context else 0) + 1) % 8] = 8.
        logits = engine.elementwise_add(torch.zeros_like(bias), bias)
        return logits.softmax(0).tolist()

    runtime = AtlasRuntimeManager(tmp_path / "registry.db")
    performance = PerformanceController(model, draft=model, num_kv_heads=1, head_dim=32)
    steering = SteeringController()
    direction = torch.linspace(-1., 1., 32, device="cuda:0")
    steering.register(2, direction, strength=.25)
    runtime.silicon_performance = performance
    runtime.silicon_steering = steering
    server = UnifiedAtlasServer(("127.0.0.1", 0), runtime, ROOT / "dashboard")
    thread = threading.Thread(target=server.serve_forever)
    thread.start()
    page = browser.new_page()
    try:
        page.goto(f"http://127.0.0.1:{server.server_port}/")
        expect(page.locator("[data-engine-badge]")).to_contain_text("bound session (cuda:0)")
        expect(page.get_by_role("slider", name="Layer 2 strength")).to_be_enabled()
        yield page, runtime, performance, steering, direction
    finally:
        page.close()
        server.shutdown()
        server.server_close()
        thread.join(timeout=10)
        assert not thread.is_alive()


def test_browser_speculation_toggle_drives_actual_nvrtc_generation(live_ui):
    page, _, performance, _, _ = live_ui
    baseline = performance.generate([0], 8)
    assert baseline.tokens == [1, 2, 3, 4, 5, 6, 7, 0]
    checkbox = page.get_by_role("checkbox", name="Speculative decoding", exact=True)
    checkbox.check()
    expect(checkbox).to_be_enabled()
    assert performance.snapshot()["speculative"]
    result = performance.generate([0], 8)
    assert result.tokens == baseline.tokens and result.stats.draft_evals > 0
    checkbox.uncheck()
    expect(checkbox).to_be_enabled()
    assert performance.generate([0], 2).stats.draft_evals == 0
    print("CHROMIUM_NVRTC_SPEC_TOGGLE_PASS actual_model_evaluations=True")


def test_browser_slider_changes_cuda_hook_and_enable_restores_strength(live_ui):
    page, _, _, steering, direction = live_ui
    slider = page.get_by_role("slider", name="Layer 2 strength")
    slider.focus()
    slider.press("End")
    expect(page.locator("[data-steering] output")).to_have_text("4")
    expect(slider).to_be_enabled()
    assert steering.snapshot()["layers"][0]["strength"] == 4.
    block = torch.nn.Identity()
    values = torch.ones((2, 32), device="cuda:0")
    enable = page.get_by_role("checkbox", name="Enable layer 2", exact=True)
    with torch.inference_mode(), steering.steering.attach(block, 2):
        torch.testing.assert_close(block(values), values + 4. * direction)
        enable.uncheck()
        expect(enable).to_be_enabled()
        torch.testing.assert_close(block(values), values, atol=0, rtol=0)
        enable.check()
        expect(enable).to_be_enabled()
        torch.testing.assert_close(block(values), values + 4. * direction)
    print("CHROMIUM_CUDA_STEERING_PASS strength=4 disabled_identity=True")


def test_browser_failed_updates_revert_to_confirmed_state(live_ui):
    page, runtime, performance, _, _ = live_ui
    runtime.silicon_steering = None
    slider = page.get_by_role("slider", name="Layer 2 strength")
    slider.focus()
    slider.press("Home")
    expect(page.locator("[data-steering-error]")).to_contain_text("HTTP 503")
    expect(slider).to_have_value("0.25")
    runtime.silicon_performance = None
    checkbox = page.get_by_role("checkbox", name="Speculative decoding", exact=True)
    checkbox.check()
    expect(page.locator("[data-performance-error]")).to_contain_text("HTTP 503")
    expect(checkbox).not_to_be_checked()
    assert performance.snapshot()["speculative"] is False
    print("CHROMIUM_HTTP_FAILURE_PASS server_rejected_changes_reverted=True")


def test_browser_unbound_controls_disabled_and_badge_honest(live_ui):
    page, runtime, _, _, _ = live_ui
    runtime.silicon_performance = None
    runtime.silicon_steering = None
    page.get_by_role("button", name="Refresh controls", exact=True).click()
    expect(page.locator("[data-engine-badge]")).to_have_text("Pure-Silicon controls unavailable")
    expect(page.get_by_role("checkbox", name="Speculative decoding", exact=True)).to_be_disabled()
    expect(page.get_by_role("slider")).to_have_count(0)
    expect(page.locator("[data-performance-error]")).to_contain_text("HTTP 503")
    expect(page.locator("[data-steering-error]")).to_contain_text("HTTP 503")


def main() -> int:
    result = pytest.main([str(Path(__file__).resolve()), "-q", "-s", "-p", "no:cacheprovider"])
    if result == pytest.ExitCode.OK:
        print("SILICON_121_CONTROLS_PASS")
    return int(result)


if __name__ == "__main__":
    raise SystemExit(main())
