"""ATLAS-133: CUDA OOM & failure-recovery guard (``TorchCudaBackend``).

Wraps ``TorchCudaModel`` behind the ``ExecutionBackend`` ABC with an explicit
OOM policy:

* ``torch.cuda.OutOfMemoryError`` from load or forward is caught — it never
  propagates as a bare crash and never masquerades as GPU success.
* ``empty_cache()`` is always called on the OOM path (and recorded on the
  handle) before any retry.
* ``policy="error"`` (default): raise the structured ``OutOfMemoryError``
  (ATLAS-009 hierarchy, code ``OOM``) with the original error as cause.
* ``policy="cpu"``: rebuild/move the model to CPU, retry exactly once, and
  mark the handle ``fallback_used=True`` with the OOM recorded — the caller
  can always tell the result did not come from the GPU.

Simulated-OOM acceptance: injected factories/models raising
``torch.cuda.OutOfMemoryError`` exercise both policies without allocating
real gigabytes; the runtime stays alive and a subsequent healthy forward
succeeds after a caught OOM.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import torch

from atlas.backends.torch_cuda_device import allocator_info, enumerate_devices
from atlas.backends.torch_cuda_model import TorchCudaModel
from atlas.errors import OutOfMemoryError as AtlasOOMError
from atlas.interfaces import ExecutionBackend, TensorSource


def _is_oom(exc: BaseException) -> bool:
    return isinstance(exc, torch.cuda.OutOfMemoryError) or "out of memory" in str(exc).lower()


@dataclass
class _CudaHandle:
    handle_id: int
    model: TorchCudaModel
    device: str
    fallback_used: bool = False
    last_error: str | None = None
    unload_count: int = 0
    cache_clears: int = 0


class TorchCudaBackend(ExecutionBackend):
    def __init__(self, device: str = "cuda:0", policy: str = "error"):
        if policy not in ("error", "cpu"):
            raise ValueError(f"policy must be 'error' or 'cpu', got {policy!r}")
        self._device = device
        self._policy = policy
        self._handles: dict[int, _CudaHandle] = {}
        self._next_id = 1
        # Factory seam for tests / alternate model builders.
        self._factory = TorchCudaModel.from_source

    # -- ABC -------------------------------------------------------------------
    def name(self) -> str:
        return "torch-cuda"

    def device_info(self) -> dict[str, Any]:
        devices = enumerate_devices()
        info: dict[str, Any] = {
            "name": self.name(),
            "requested_device": self._device,
            "policy": self._policy,
            "cuda_available": torch.cuda.is_available(),
            "device_count": len(devices),
            "devices": [vars(d) for d in devices],
        }
        if devices:
            try:
                idx = int(str(self._device).split(":")[-1]) if ":" in self._device else 0
                info["allocator"] = allocator_info(idx)
            except Exception as exc:
                info["allocator_error"] = str(exc)
        return info

    def is_available(self) -> bool:
        return bool(torch.cuda.is_available() and torch.cuda.device_count() > 0)

    # -- OOM handling ------------------------------------------------------------
    @staticmethod
    def _clear_cache(handle: _CudaHandle | None = None) -> None:
        torch.cuda.empty_cache()
        if handle is not None:
            handle.cache_clears += 1

    def _handle_oom(self, exc: BaseException, handle: _CudaHandle | None,
                    rebuild) -> Any:
        """Recovery decision after an OOM: structured error or one CPU retry."""
        self._clear_cache(handle)
        if handle is not None:
            handle.last_error = f"{type(exc).__name__}: {exc}"
        if self._policy != "cpu":
            raise AtlasOOMError(cause=f"{type(exc).__name__}: {exc}") from exc
        result = rebuild()  # exactly one explicit CPU-fallback attempt
        if handle is not None:
            handle.fallback_used = True
        return result

    # -- lifecycle -----------------------------------------------------------------
    def load_model(self, source: TensorSource, profile: dict[str, Any]) -> _CudaHandle:
        if not isinstance(source, TensorSource):
            raise TypeError(f"source must be a TensorSource, got {type(source).__name__}")
        device = str((profile or {}).get("device", self._device))
        try:
            model = self._factory(source, device=device)
            used_device = device
        except BaseException as exc:
            if not _is_oom(exc):
                raise
            def rebuild():
                return self._factory(source, device="cpu")
            model = self._handle_oom(exc, None, rebuild)
            used_device = "cpu"
        handle = _CudaHandle(handle_id=self._next_id, model=model, device=used_device,
                             fallback_used=(used_device == "cpu" and self._policy == "cpu"))
        self._next_id += 1
        self._handles[handle.handle_id] = handle
        return handle

    def _live(self, handle: Any) -> _CudaHandle:
        live = self._handles.get(getattr(handle, "handle_id", None))
        if live is None or live is not handle:
            raise ValueError(f"unknown handle: {handle!r}")
        return live

    def unload_model(self, handle: Any) -> None:
        live = self._live(handle)
        live.unload_count += 1
        self._handles.pop(live.handle_id, None)
        live.model = None  # type: ignore[assignment]
        self._clear_cache()

    def forward(self, handle: Any, token_ids: list[int], kv_cache: Any = None):
        live = self._live(handle)
        if not token_ids:
            raise ValueError("token_ids must be non-empty")
        try:
            return live.model.forward(list(token_ids))
        except BaseException as exc:
            if not _is_oom(exc):
                raise

            def rebuild():
                # Move the existing model to CPU and retry once, openly.
                live.model.module.to("cpu")
                live.model.device = torch.device("cpu")
                live.device = "cpu"
                return live.model.forward(list(token_ids))

            return self._handle_oom(exc, live, rebuild)
