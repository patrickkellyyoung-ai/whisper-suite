"""Live per-layer activation steering with native NVRTC tensor updates."""
from __future__ import annotations

import ctypes
import math
import sys
import threading
from dataclasses import dataclass, replace
from pathlib import Path

import torch

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from atlas.silicon.kernels.rmsnorm_cu import _DTYPES
from atlas.silicon.kernels.swiglu_cu import _HELPERS
from atlas.silicon.nvrtc_driver import get_driver


_BODY = r"""
template<int Type, int Direction>
__device__ void atlas_steer(const void* x, const void* direction, const unsigned char* mask,
                           void* out, unsigned long long n, int hidden, float strength) {
    for (unsigned long long i = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
         i < n; i += (unsigned long long)gridDim.x * blockDim.x) {
        float value = atlas_gated::load<Type>(x, i);
        if (!mask || mask[i / hidden])
            value += strength * atlas_gated::load<Direction>(direction, i % hidden);
        atlas_gated::store<Type>(out, i, value);
    }
}
"""
STEERING_CU = _HELPERS + _BODY + "\n".join(
    f'extern "C" __global__ void atlas_steer_{value_name}_{direction_name}'
    f'(const void* x, const void* d, const unsigned char* mask, void* out,'
    f'unsigned long long n, int hidden, float strength) {{'
    f'atlas_steer<{value_type}, {direction_type}>(x, d, mask, out, n, hidden, strength);}}'
    for value_type, value_name in _DTYPES.values()
    for direction_type, direction_name in _DTYPES.values()
)


def _strength(value: float) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError("strength must be finite float32")
    try:
        converted = ctypes.c_float(value).value
    except OverflowError as error:
        raise ValueError("strength must be finite float32") from error
    if not math.isfinite(converted):
        raise ValueError("strength must be finite float32")
    return converted


def steer_activation(values: torch.Tensor, direction: torch.Tensor, strength: float, *,
                     token_mask: torch.Tensor | None = None) -> torch.Tensor:
    """Out-of-place ``values + strength*direction`` on selected token rows."""
    tensors = (values, direction) if token_mask is None else (values, direction, token_mask)
    if any(not isinstance(value, torch.Tensor) for value in tensors):
        raise TypeError("steering inputs must be torch.Tensor instances")
    if values.device.type != "cuda" or any(value.device != values.device for value in tensors):
        raise ValueError("steering inputs must share a CUDA device")
    if values.dtype not in _DTYPES or direction.dtype not in _DTYPES:
        raise ValueError("activation and direction must use FP32/FP16/BF16")
    if values.ndim < 1 or not 1 <= values.shape[-1] <= 2**31 - 1 or direction.shape != (values.shape[-1],):
        raise ValueError("direction must match the nonempty activation hidden dimension")
    if token_mask is not None and (token_mask.shape != values.shape[:-1] or token_mask.dtype != torch.bool):
        raise ValueError("token_mask must be bool and match the activation token shape")
    if any(not value.is_contiguous() for value in tensors):
        raise ValueError("steering inputs must be contiguous")
    if any(value.requires_grad for value in tensors):
        raise ValueError("activation steering is inference-only; detach inputs explicitly")
    strength = _strength(strength)
    with torch.cuda.device(values.device):
        output = torch.empty_like(values)
        count = values.numel()
        if count == 0:
            return output
        driver = get_driver()
        name = f"atlas_steer_{_DTYPES[values.dtype][1]}_{_DTYPES[direction.dtype][1]}"
        function = driver.get_function(STEERING_CU, name, device_idx=values.device.index)
        stream = torch.cuda.current_stream(values.device)
        driver.launch(function, (min((count + 255) // 256, 65535), 1, 1), (256, 1, 1),
                      [values, direction, token_mask if token_mask is not None else ctypes.c_uint64(0),
                       output, ctypes.c_uint64(count), ctypes.c_int32(values.shape[-1]), ctypes.c_float(strength)],
                      stream_ptr=stream.cuda_stream)
        for value in tensors:
            value.record_stream(stream)
        return output


@dataclass(frozen=True)
class _Direction:
    vector: torch.Tensor
    strength: float
    ready: torch.cuda.Event


class ActivationSteering:
    """Thread-safe live direction snapshots and removable PyTorch block hooks.

    Set directions on the destination GPU. Each vector is privately cloned and
    event-fenced, so replacing/removing it does not race an in-flight hook.
    Explicit native block loops may call apply(layer, hidden) directly; PyTorch
    modules use attach(). Disabled layers are identity operations.
    """

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._directions: dict[int, _Direction] = {}

    @staticmethod
    def _layer(layer: int) -> None:
        if isinstance(layer, bool) or not isinstance(layer, int) or layer < 0:
            raise ValueError("layer must be a nonnegative integer")

    def set_direction(self, layer: int, vector: torch.Tensor, *, strength: float = 1.) -> None:
        self._layer(layer)
        strength = _strength(strength)
        if (not isinstance(vector, torch.Tensor) or vector.device.type != "cuda"
                or vector.dtype not in _DTYPES or vector.ndim != 1 or vector.numel() < 1
                or not vector.is_contiguous() or vector.requires_grad):
            raise ValueError("vector must be a nonempty contiguous inference-only CUDA FP32/FP16/BF16 vector")
        with torch.cuda.device(vector.device):
            owned = vector.clone()
            ready = torch.cuda.Event()
            ready.record(torch.cuda.current_stream(vector.device))
        with self._lock:
            self._directions[layer] = _Direction(owned, strength, ready)

    def set_strength(self, layer: int, strength: float) -> None:
        self._layer(layer)
        strength = _strength(strength)
        with self._lock:
            self._directions[layer] = replace(self._directions[layer], strength=strength)

    def clear(self, layer: int) -> None:
        self._layer(layer)
        with self._lock:
            self._directions.pop(layer, None)

    def apply(self, layer: int, hidden: torch.Tensor, *,
              token_mask: torch.Tensor | None = None) -> torch.Tensor:
        self._layer(layer)
        with self._lock:
            direction = self._directions.get(layer)
        if direction is None:
            return hidden
        if not isinstance(hidden, torch.Tensor) or hidden.device != direction.vector.device:
            raise ValueError("layer activation must be a tensor on the direction device")
        torch.cuda.current_stream(hidden.device).wait_event(direction.ready)
        return steer_activation(hidden, direction.vector, direction.strength, token_mask=token_mask)

    def attach(self, module: torch.nn.Module, layer: int):
        """Return a removable hook handle, also usable as a context manager.

        Accept tensor block outputs or plain tuples whose first item is hidden
        state; cache/auxiliary tuple items are preserved by identity.
        """
        self._layer(layer)
        if not isinstance(module, torch.nn.Module):
            raise TypeError("module must be a torch.nn.Module")

        def hook(_module, _inputs, output):
            if isinstance(output, torch.Tensor):
                return self.apply(layer, output)
            if type(output) is tuple and output and isinstance(output[0], torch.Tensor):
                return (self.apply(layer, output[0]), *output[1:])
            raise TypeError("steering hook requires tensor output or plain (hidden, ...) tuple")

        return module.register_forward_hook(hook)


def main() -> int:
    import pytest

    tests = Path(__file__).resolve().parents[2] / "tests" / "silicon" / "test_silicon_074_steering.py"
    result = pytest.main([str(tests), "-q", "-s"])
    if result == 0:
        print("SILICON_074_OK")
    return result


if __name__ == "__main__":
    raise SystemExit(main())
