"""WHISP-405: PyTorch tensor & CUDA device helper via `pyimport torch`.

Converts between ``std.tensor`` Tensors and PyTorch tensors with
honest sharing semantics: CPU float64 tensors cross with **no copy**
(Whisper tensor memoryview -> NumPy -> ``torch.from_numpy``, so writes
are visible on both sides), while device moves (CUDA), dtype changes
and ``copy=True`` are explicit copies, reported in the result.
``device_info()``/``default_device()`` describe the CUDA topology
honestly (empty list when CUDA is unavailable, never fabricated).
Torch is imported lazily; without it every entry point raises
``TorchBridgeError("TORCH_MISSING", ...)``.
"""
from __future__ import annotations

from dataclasses import dataclass

from whisper_lang.runtime.numpy_bridge import from_numpy as _tensor_from_numpy
from whisper_lang.runtime.numpy_bridge import to_numpy as _tensor_to_numpy
from whisper_lang.stdlib.tensor import Tensor


class TorchBridgeError(ValueError):
    def __init__(self, code: str, message: str):
        super().__init__(f"{code}: {message}")
        self.code = code


@dataclass(frozen=True)
class TorchInterop:
    value: object        # Tensor or torch.Tensor, per direction
    copied: bool
    device: str          # torch device string the value lives on
    dtype: str


def _torch():
    try:
        import torch
    except ImportError as exc:  # pragma: no cover - host dependent
        raise TorchBridgeError(
            "TORCH_MISSING", f"PyTorch is not available on this host: {exc}") from exc
    return torch


def cuda_available() -> bool:
    return bool(_torch().cuda.is_available())


def device_info() -> list[dict]:
    """Per-device CUDA info ([] when CUDA is unavailable)."""
    torch = _torch()
    if not torch.cuda.is_available():
        return []
    infos = []
    for idx in range(torch.cuda.device_count()):
        props = torch.cuda.get_device_properties(idx)
        infos.append({
            "index": idx,
            "name": props.name,
            "total_memory": int(props.total_memory),
            "capability": (int(props.major), int(props.minor)),
            "multi_processor_count": int(props.multi_processor_count),
        })
    return infos


def default_device(prefer_cuda: bool = True) -> str:
    torch = _torch()
    if prefer_cuda and torch.cuda.is_available():
        return "cuda:0"
    return "cpu"


def _validate_device(torch, device: str) -> str:
    if not isinstance(device, str) or not device:
        raise TorchBridgeError("BAD_DEVICE", f"device must be a non-empty string, got {device!r}")
    try:
        resolved = torch.device(device)
    except (RuntimeError, ValueError) as exc:
        raise TorchBridgeError("BAD_DEVICE", f"invalid device {device!r}: {exc}") from exc
    if resolved.type == "cuda":
        if resolved.index is not None and resolved.index >= torch.cuda.device_count():
            raise TorchBridgeError(
                "BAD_DEVICE",
                f"cuda:{resolved.index} requested but only "
                f"{torch.cuda.device_count()} CUDA device(s) present")
        if not torch.cuda.is_available():
            raise TorchBridgeError("NO_CUDA", "CUDA is not available on this host")
    return str(resolved)


def tensor_to_torch(tensor: Tensor, *, device: str | None = None,
                    dtype: str | None = None, copy: bool = False) -> TorchInterop:
    """std.tensor -> torch.Tensor. CPU+float64 shares memory unless
    ``copy``/dtype/device forces a move (reported in ``copied``)."""
    torch = _torch()
    if not isinstance(tensor, Tensor):
        raise TorchBridgeError(
            "BAD_TYPE", f"expected std.tensor Tensor, got {type(tensor).__name__}")
    target_device = _validate_device(torch, device) if device else "cpu"
    arr = _tensor_to_numpy(tensor, copy=copy)
    result = torch.from_numpy(arr)
    copied = bool(copy)
    if dtype is not None and str(result.dtype) != dtype:
        result = result.to(dtype=getattr(torch, dtype, None) or _dtype(torch, dtype))
        copied = True
    if str(result.device) != target_device:
        result = result.to(device=target_device)
        copied = True
    return TorchInterop(result, copied, str(result.device), str(result.dtype))


def _dtype(torch, name: str):
    try:
        return getattr(torch, name)
    except AttributeError as exc:
        raise TorchBridgeError("BAD_DTYPE", f"unknown torch dtype {name!r}") from exc


def torch_to_tensor(th, *, on_dtype: str = "error") -> TorchInterop:
    """torch.Tensor -> std.tensor. CPU float64 shares memory; CUDA
    tensors are copied to CPU (``copied=True``); dtype policy as in
    ``numpy_bridge.from_numpy``."""
    torch = _torch()
    if not isinstance(th, torch.Tensor):
        raise TorchBridgeError(
            "BAD_TYPE", f"expected torch.Tensor, got {type(th).__name__}")
    device = str(th.device)
    copied = False
    cpu = th
    if th.device.type != "cpu":
        cpu = th.detach().to("cpu")
        copied = True
    if str(cpu.dtype) != "torch.float64":
        if on_dtype == "error":
            raise TorchBridgeError(
                "DTYPE_MISMATCH",
                f"expected float64 for zero-copy interop, got {cpu.dtype} "
                f"(pass on_dtype='cast' to convert, which copies)")
        cpu = cpu.double()
        copied = True
    if not cpu.is_contiguous():
        cpu = cpu.contiguous()
        copied = True
    result = _tensor_from_numpy(cpu.numpy(), on_dtype="error", on_layout="error")
    return TorchInterop(result.tensor, copied or result.copied, device, "float64")


def move(th, device: str):
    """Move a torch tensor to ``device`` (validated); returns the tensor."""
    torch = _torch()
    if not isinstance(th, torch.Tensor):
        raise TorchBridgeError(
            "BAD_TYPE", f"expected torch.Tensor, got {type(th).__name__}")
    return th.to(device=_validate_device(torch, device))


def torch_from_list(values, *, device: str | None = None, dtype: str = "float64"):
    """Convenience: nested-list values -> torch tensor on ``device``."""
    torch = _torch()
    target = _validate_device(torch, device) if device else "cpu"
    tensor = Tensor(values)
    result = tensor_to_torch(tensor, device=target, dtype=dtype)
    return result.value


__all__ = [
    "TorchBridgeError", "TorchInterop", "cuda_available", "device_info",
    "default_device", "tensor_to_torch", "torch_to_tensor", "move",
    "torch_from_list",
]
