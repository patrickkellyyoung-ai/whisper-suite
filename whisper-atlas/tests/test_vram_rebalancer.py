"""Real CUDA load accounting under synthetic tight ceilings (ATLAS-405)."""
import sys
from pathlib import Path

import pytest
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from atlas.offload.vram_rebalancer import (
    DeviceCeiling, module_storage_bytes, rebalance_layers,
)

requires_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires actual CUDA")


@requires_cuda
@pytest.mark.parametrize("fitting_layers", [0, 1, 2, 3])
def test_tight_ceiling_spills_before_oom_and_preserves_outputs(fitting_layers):
    torch.manual_seed(405)
    layers = [nn.Linear(64, 64, bias=False) for _ in range(3)]
    input = torch.randn(2, 64)
    with torch.no_grad():
        expected = input
        for layer in layers:
            expected = layer(expected)
    layer_bytes = module_storage_bytes(layers[0])
    result = rebalance_layers(layers, [DeviceCeiling("cuda:0", fitting_layers * layer_bytes)])
    assert [record.device for record in result.measurements] == (
        ["cuda:0"] * fitting_layers + ["cpu"] * (3 - fitting_layers)
    )
    assert result.used_bytes["cuda:0"] <= fitting_layers * layer_bytes
    assert sum(record.allocated_bytes for record in result.measurements) == result.used_bytes["cuda:0"]
    with torch.no_grad():
        actual = input
        for layer in result.layers:
            actual = layer(actual.to(next(layer.parameters()).device))
    torch.testing.assert_close(actual.cpu(), expected, atol=1e-6, rtol=1e-5)
    for record in result.measurements[fitting_layers:]:
        assert "CPU" in record.reason or "exceeds" in record.reason


def test_packed_buffers_and_shared_storage_are_counted():
    layer = nn.Module()
    weight = torch.ones(16, 16)
    layer.register_buffer("weight", weight)
    layer.register_buffer("view", weight[:, :8])
    layer.register_buffer("scales", torch.ones(16))
    assert module_storage_bytes(layer) == 16 * 16 * 4 + 16 * 4
    other = nn.Module()
    other.register_buffer("tied", weight)
    with pytest.raises(ValueError, match="shared storage"):
        rebalance_layers([layer, other], [])


def test_invalid_device_and_layer_inputs_are_rejected():
    for device in ("cpu", "cuda:999", "cuda:256", "cuda:-1", "cuda"):
        with pytest.raises(ValueError, match="CUDA device"):
            DeviceCeiling(device, 100)
    for layers in ([], [object()]):
        with pytest.raises(ValueError, match="nn.Module"):
            rebalance_layers(layers, [])
    with pytest.raises(ValueError, match="materialized"):
        rebalance_layers([nn.Linear(8, 8, device="meta")], [])
    layers = [nn.Linear(8, 8) for _ in range(2)]
    result = rebalance_layers(layers, [])
    assert all(record.device == "cpu" and record.allocated_bytes == 0
               for record in result.measurements)


@requires_cuda
def test_live_reserve_prevents_admission_without_loading():
    layer = nn.Linear(64, 64, bias=False)
    free, _ = torch.cuda.mem_get_info("cuda:0")
    result = rebalance_layers([layer], [DeviceCeiling("cuda:0", 1024 * 1024, free + 1024)])
    assert result.measurements[0].device == "cpu"
    assert result.used_bytes["cuda:0"] == 0


def main() -> int:
    result = pytest.main([__file__, "-q"])
    if result == 0:
        print("ATLAS_405_TESTS_OK")
    return result


if __name__ == "__main__":
    raise SystemExit(main())
