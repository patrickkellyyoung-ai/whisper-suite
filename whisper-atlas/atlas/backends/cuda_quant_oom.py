"""Spill the remaining packed layers to CPU after a VRAM cap or CUDA OOM.

Only torch.cuda.OutOfMemoryError triggers allocator recovery. Other failures
propagate. Already loaded GPU layers remain resident; fallback is permanent
for the rest of this load, explicitly recorded and logged.
"""
from __future__ import annotations

import gc
import logging
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Sequence

import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from atlas.backends.cuda_q_legacy import QLegacyLinear

LOG = logging.getLogger(__name__)


@dataclass(frozen=True)
class PackedLayerSpec:
    name: str
    qtype: str
    shape: tuple[int, int]
    packed: torch.Tensor

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name:
            raise ValueError("layer name must be non-empty")
        if not isinstance(self.qtype, str) or not self.qtype:
            raise ValueError("layer quant type must be non-empty")
        if len(self.shape) != 2 or any(isinstance(n, bool) or not isinstance(n, int) or n < 1
                                       for n in self.shape):
            raise ValueError("layer shape must contain positive (out, in) dimensions")
        if not isinstance(self.packed, torch.Tensor) or self.packed.dtype != torch.uint8:
            raise TypeError("packed weight must be a uint8 tensor")
        if self.packed.device.type != "cpu" or not self.packed.is_contiguous() or not self.packed.numel():
            raise ValueError("packed source must be a non-empty contiguous CPU tensor")

    @property
    def nbytes(self) -> int:
        return self.packed.numel() * self.packed.element_size()


class PackedQuantLinear(nn.Module):
    """CPU/CUDA packed legacy linear, reusing validated GGML Q5/Q8 decoders.

    Other quant types use their paired CPU/CUDA factories in load_hybrid_layers;
    unsupported formats are rejected, never treated as a generic byte scale.
    """
    def __init__(self, spec: PackedLayerSpec, device: torch.device):
        super().__init__()
        linear = QLegacyLinear.from_packed(spec.name, spec.qtype, spec.packed,
                                          spec.shape, device=device)
        self.name, self.qtype, self.shape = spec.name, spec.qtype, spec.shape
        self.register_buffer("weight_packed", linear.buf.data)

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        from atlas.backends.cuda_quant_buffer import CudaQuantBuffer

        buffer = CudaQuantBuffer(self.name, self.qtype, self.shape,
                                 self.weight_packed, block_size=32)
        return QLegacyLinear(buffer)(hidden)


LayerFactory = Callable[[PackedLayerSpec, torch.device], nn.Module]


class HybridQuantExecutor(nn.Module):
    def __init__(self, layers: Sequence[nn.Module], devices: Sequence[torch.device],
                 gpu_bytes: int, spill_reason: str | None):
        super().__init__()
        self.layers = nn.ModuleList(layers)
        self.devices = tuple(devices)
        self.gpu_bytes = gpu_bytes
        self.spill_reason = spill_reason
        self.closed = False

    @property
    def fallback_used(self) -> bool:
        return self.spill_reason is not None

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        if self.closed:
            raise RuntimeError("hybrid executor is closed")
        if not isinstance(hidden, torch.Tensor) or not hidden.is_floating_point():
            raise TypeError("hidden must be a floating-point tensor")
        for layer, device in zip(self.layers, self.devices):
            hidden = layer(hidden.to(device))
        return hidden

    def close(self) -> None:
        if self.closed:
            return
        had_gpu = any(device.type == "cuda" for device in self.devices)
        self.layers = nn.ModuleList()
        self.gpu_bytes = 0
        self.closed = True
        if had_gpu:
            torch.cuda.empty_cache()


def load_hybrid_layers(
    specs: Sequence[PackedLayerSpec], *, device: str | torch.device = "cuda:0",
    vram_cap_bytes: int | None = None, reserved_bytes: int = 0,
    cuda_factory: LayerFactory = PackedQuantLinear,
    cpu_factory: LayerFactory = PackedQuantLinear,
) -> HybridQuantExecutor:
    """Load in order, spilling the current and all later layers on first OOM.

    The optional cap is a policy budget for packed weights plus reserved_bytes;
    it does not claim the actual allocator has that much free VRAM. CUDA OOM
    still catches runtime contention. Without a cap, query actual free VRAM.
    """
    gpu = torch.device(device)
    if gpu.type != "cuda":
        raise ValueError("requested device must be CUDA")
    for name, value in (("reserved_bytes", reserved_bytes), ("vram_cap_bytes", vram_cap_bytes)):
        if value is not None and (isinstance(value, bool) or not isinstance(value, int) or value < 0):
            raise ValueError(f"{name} must be a non-negative integer")
    if not specs or any(not isinstance(spec, PackedLayerSpec) for spec in specs):
        raise ValueError("specs must be a non-empty sequence of PackedLayerSpec")
    if len({spec.name for spec in specs}) != len(specs):
        raise ValueError("packed layer names must be unique")
    if not callable(cuda_factory) or not callable(cpu_factory):
        raise TypeError("CPU and CUDA layer factories must be callable")
    available = torch.cuda.is_available()
    if gpu.index is None:
        gpu = torch.device("cuda", torch.cuda.current_device() if available else 0)
    budget = vram_cap_bytes
    if available and budget is None:
        budget, _ = torch.cuda.mem_get_info(gpu)
    spill_reason = None if available else "CUDA is unavailable"
    used = 0
    layers: list[nn.Module] = []
    devices: list[torch.device] = []
    warned = False
    for spec in specs:
        if spill_reason is None and budget is not None and reserved_bytes + used + spec.nbytes > budget:
            spill_reason = f"packed VRAM cap exceeded at {spec.name} (cap={budget} bytes)"
        module = None
        if spill_reason is None:
            try:
                module = cuda_factory(spec, gpu)
            except torch.cuda.OutOfMemoryError as exc:
                spill_reason = f"CUDA OOM allocating {spec.name}: {exc}"
                exc.__traceback__ = None
                gc.collect()
                torch.cuda.empty_cache()
        target = gpu if spill_reason is None else torch.device("cpu")
        if spill_reason is not None:
            if not warned:
                LOG.warning("Spilling %s and remaining packed layers to CPU: %s", spec.name, spill_reason)
                warned = True
            module = cpu_factory(spec, target)
        if not isinstance(module, nn.Module):
            raise TypeError(f"factory for {spec.name} must return a torch module")
        storage = list(module.parameters()) + list(module.buffers())
        if not storage or any(tensor.device != target for tensor in storage):
            raise ValueError(f"factory for {spec.name} must keep all layer storage on {target}")
        if target.type == "cuda":
            used += spec.nbytes
        layers.append(module)
        devices.append(target)
    return HybridQuantExecutor(layers, devices, used, spill_reason)


def main() -> None:
    import unittest

    suite = unittest.defaultTestLoader.discover(str(ROOT / "tests"), pattern="test_cuda_quant_oom.py")
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    if not result.wasSuccessful():
        raise SystemExit(1)
    print("ATLAS360_QUANT_OOM_OK")


if __name__ == "__main__":
    main()
