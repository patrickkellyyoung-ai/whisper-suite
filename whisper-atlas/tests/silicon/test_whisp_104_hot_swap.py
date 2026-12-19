"""SILICON-104: Model warm-swapper (zero-leak VRAM release & instant switch).

Validates the ModelHotSwapper with real CUDA allocation.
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
def test_hot_swap_load_and_switch():
    """Test loading and switching between models."""
    swapper = ModelHotSwapper(device=0)

    m1 = swapper.load_model("model-a", "/path/to/model-a.gguf", 100 * 1024 * 1024)
    assert m1.model_id == "model-a"
    assert swapper.get_active_model().model_id == "model-a"
    assert swapper.vram_used() == 100 * 1024 * 1024

    m2 = swapper.switch_model("model-b", "/path/to/model-b.gguf", 200 * 1024 * 1024)
    assert m2.model_id == "model-b"
    assert swapper.get_active_model().model_id == "model-b"
    assert swapper.vram_used() == 200 * 1024 * 1024
    assert "model-a" not in swapper.list_models()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
def test_hot_swap_unload():
    """Test unloading releases VRAM."""
    swapper = ModelHotSwapper(device=0)
    swapper.load_model("model-a", "/path/to/model-a.gguf", 100 * 1024 * 1024)
    assert swapper.vram_used() == 100 * 1024 * 1024

    assert swapper.unload_model("model-a") is True
    assert swapper.vram_used() == 0
    assert swapper.get_active_model() is None


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
def test_hot_swap_stats():
    """Test VRAM statistics."""
    swapper = ModelHotSwapper(device=0)
    swapper.load_model("model-a", "/path/to/model-a.gguf", 50 * 1024 * 1024)

    stats = swapper.stats()
    assert stats["used_bytes"] == 50 * 1024 * 1024
    assert stats["num_models"] == 1
    assert stats["active_model"] == "model-a"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
def test_hot_swap_reload_same_model():
    """Test reloading same model doesn't duplicate."""
    swapper = ModelHotSwapper(device=0)
    swapper.load_model("model-a", "/path/to/model-a.gguf", 100 * 1024 * 1024)
    swapper.load_model("model-a", "/path/to/model-a.gguf", 100 * 1024 * 1024)

    stats = swapper.stats()
    assert stats["num_models"] == 1
    assert stats["used_bytes"] == 100 * 1024 * 1024


if __name__ == "__main__":
    rc = pytest.main([__file__, "-v"])
    if rc == 0:
        print("SILICON-104 PASS: Model warm-swapper verified")
    raise SystemExit(rc)
