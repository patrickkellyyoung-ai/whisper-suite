"""SILICON-114: VRAM zero-leak hot-swap stress test (10 consecutive load/unloads).

Stress-tests the ModelHotSwapper with 10 consecutive load/unload cycles,
verifying zero VRAM leaks after each cycle.
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch
import pytest

from atlas.silicon.hot_swap import ModelHotSwapper


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
def test_hot_swap_stress_10_cycles_zero_leak():
    """10 consecutive load/unload cycles must leave zero VRAM leaked."""
    swapper = ModelHotSwapper(device=0)

    for cycle in range(10):
        model_id = f"model-cycle-{cycle}"
        path = f"/path/to/model-{cycle}.gguf"
        vram_bytes = 50 * 1024 * 1024  # 50 MB per model

        # Load
        model = swapper.load_model(model_id, path, vram_bytes)
        assert model.model_id == model_id
        assert swapper.get_active_model().model_id == model_id

        # Verify VRAM used
        stats = swapper.stats()
        assert stats["used_bytes"] == vram_bytes

        # Unload
        assert swapper.unload_model(model_id) is True

        # Verify VRAM fully released
        stats = swapper.stats()
        assert stats["used_bytes"] == 0, f"Cycle {cycle}: VRAM leaked {stats['used_bytes']} bytes"
        assert swapper.get_active_model() is None

    # Final check: no VRAM leaked after all cycles
    stats = swapper.stats()
    assert stats["used_bytes"] == 0
    assert stats["num_models"] == 0
    assert swapper.get_active_model() is None


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
def test_hot_swap_stress_10_cycles_switch():
    """10 consecutive switch cycles must not accumulate VRAM."""
    swapper = ModelHotSwapper(device=0)

    for cycle in range(10):
        model_id = f"model-switch-{cycle}"
        path = f"/path/to/model-{cycle}.gguf"
        vram_bytes = 75 * 1024 * 1024  # 75 MB per model

        model = swapper.switch_model(model_id, path, vram_bytes)
        assert model.model_id == model_id
        assert swapper.get_active_model().model_id == model_id

        stats = swapper.stats()
        assert stats["used_bytes"] == vram_bytes, f"Cycle {cycle}: expected {vram_bytes}, got {stats['used_bytes']}"

    # Final state: only last model loaded
    stats = swapper.stats()
    assert stats["used_bytes"] == 75 * 1024 * 1024
    assert stats["num_models"] == 1


if __name__ == "__main__":
    rc = pytest.main([__file__, "-v"])
    if rc == 0:
        print("SILICON-114 PASS: VRAM zero-leak hot-swap stress test verified")
    raise SystemExit(rc)
