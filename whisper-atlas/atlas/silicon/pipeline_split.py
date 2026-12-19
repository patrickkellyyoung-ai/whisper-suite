"""Inference layer-split execution across explicitly assigned CUDA devices."""
from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Sequence

import torch

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from atlas.silicon.gpu_p2p import TransferStats, transfer_activation
from atlas.silicon.nvrtc_driver import get_driver


@dataclass(frozen=True)
class PipelineResult:
    output: torch.Tensor
    transfers: tuple[TransferStats, ...]
    microbatches: int
    layer_devices: tuple[int, ...]


class LayerSplitExecutor:
    """Run tensor-to-tensor layers in order with explicit CUDA placement.

    Layers may be native NVRTC callables or already-placed torch modules.
    Module weights are never moved implicitly. Callbacks must enqueue on their
    assigned device's current stream and preserve the leading batch dimension.
    The existing transfer helper chooses P2P or real host staging and synchronizes
    transfers. Microbatches bound activation size; concurrent stage overlap and
    throughput improvement are deliberately not claimed by this executor.
    """

    def __init__(self, layers: Sequence[Callable[[torch.Tensor], torch.Tensor]],
                 devices: Sequence[int], *, force_staged: bool = False):
        layers, devices = tuple(layers), tuple(devices)
        if not layers or len(layers) != len(devices) or any(not callable(layer) for layer in layers):
            raise ValueError("provide a nonempty callable layer list and one device per layer")
        count = torch.cuda.device_count()
        if any(isinstance(device, bool) or not isinstance(device, int) or not 0 <= device < count
               for device in devices):
            raise ValueError("every layer device must be a live CUDA ordinal")
        if not isinstance(force_staged, bool):
            raise ValueError("force_staged must be bool")
        for index, (layer, device) in enumerate(zip(layers, devices)):
            if isinstance(layer, torch.nn.Module):
                tensors = (*layer.parameters(), *layer.buffers())
                if any(value.device != torch.device("cuda", device) for value in tensors):
                    raise ValueError(f"layer {index} parameters/buffers must already be on cuda:{device}")
        get_driver()
        self._layers, self._devices = layers, devices
        self._force_staged = force_staged

    @property
    def layer_devices(self) -> tuple[int, ...]:
        return self._devices

    @torch.inference_mode()
    def run(self, hidden: torch.Tensor, *, microbatch_size: int | None = None) -> PipelineResult:
        if (not isinstance(hidden, torch.Tensor) or hidden.ndim < 1 or hidden.shape[0] < 1
                or hidden.device.type not in ("cpu", "cuda") or not hidden.is_floating_point()):
            raise ValueError("hidden must be a nonempty floating CPU/CUDA tensor with a batch dimension")
        if hidden.requires_grad:
            raise ValueError("layer-split execution is inference-only; detach hidden explicitly")
        size = hidden.shape[0] if microbatch_size is None else microbatch_size
        if isinstance(size, bool) or not isinstance(size, int) or size < 1:
            raise ValueError("microbatch_size must be a positive integer")
        transfers, outputs = [], []
        for start in range(0, hidden.shape[0], size):
            activation = hidden[start:start + size]
            rows = activation.shape[0]
            for index, (layer, device) in enumerate(zip(self._layers, self._devices)):
                target = torch.device("cuda", device)
                if activation.device != target:
                    if activation.device.type == "cuda":
                        # The transfer helper must see work from a nondefault
                        # producer stream before starting its staged host copy.
                        torch.cuda.current_stream(activation.device).synchronize()
                    activation, stats = transfer_activation(
                        activation, target, non_blocking=False,
                        use_staged_host=True if self._force_staged else None,
                    )
                    transfers.append(stats)
                with torch.cuda.device(target):
                    result = layer(activation)
                if not isinstance(result, torch.Tensor) or result.device != target:
                    raise ValueError(f"layer {index} must return a tensor on cuda:{device}")
                if result.ndim < 1 or result.shape[0] != rows:
                    raise ValueError(f"layer {index} changed the leading microbatch dimension")
                activation = result
            outputs.append(activation)
        with torch.cuda.device(self._devices[-1]):
            output = outputs[0] if len(outputs) == 1 else torch.cat(outputs, dim=0)
        return PipelineResult(output, tuple(transfers), len(outputs), self._devices)


def main() -> int:
    import pytest

    if torch.cuda.device_count() < 2:
        raise RuntimeError("SILICON-076 acceptance requires two live CUDA devices")
    tests = Path(__file__).resolve().parents[2] / "tests" / "silicon" / "test_silicon_076_pipeline.py"
    result = pytest.main([str(tests), "-q", "-s"])
    if result == 0:
        print("SILICON_076_OK")
    return result


if __name__ == "__main__":
    raise SystemExit(main())
