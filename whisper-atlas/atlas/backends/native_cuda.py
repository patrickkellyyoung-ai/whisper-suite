"""ATLAS-201: ``NativeCudaBackend`` plugin — PyTorch-free native CUDA backend.

Registers ``native-cuda`` alongside ``cpu-native`` and ``torch-cuda`` in the
backend registry (ATLAS-127). Wraps the ``atlas_core`` native CUDA FFI
(``atlas_cuda_load`` / ``atlas_cuda_forward`` / ``atlas_cuda_unload``, Epic 10)
behind the ``ExecutionBackend`` ABC via ctypes — no PyTorch anywhere.

Honesty contract (mirrors ``CpuNativeBackend``): ``is_available()`` is True
only when the native library loads, reports ABI 1, and exposes all three
CUDA FFI symbols. Until the FFI lands, availability is reported False,
``load_model`` still registers a validated handle, and ``forward`` raises
``BackendFailureError`` instead of fabricating logits. The real FFI call
convention follows the CPU backend's per-token pattern:
``atlas_cuda_forward(handle, token_id u32, pos, out f32*, out_len) -> i32``
returning the last token's logits; injected test doubles use the plain
Python convention (load(path, profile_json) -> handle, forward(handle,
tokens) -> token list) so the contract is testable without hardware builds.
"""
from __future__ import annotations

import ctypes
import json
import os
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from atlas.backends.cpu_native import _candidate_libraries
from atlas.errors import BackendFailureError
from atlas.interfaces import ExecutionBackend, TensorSource

ABI_SUPPORTED = 1
FFI_SYMBOLS = ("atlas_cuda_load", "atlas_cuda_forward", "atlas_cuda_unload")


@dataclass
class _CudaHandle:
    handle_id: int
    source: TensorSource
    profile: dict[str, Any]
    native_handle: Any = None
    loaded_at: float = field(default_factory=time.time)
    unloaded: bool = False


class NativeCudaBackend(ExecutionBackend):
    """GPU execution backend backed by the Rust ``atlas_core`` CUDA C-ABI."""

    def __init__(self, library_path: str | Path | None = None, library: Any = None,
                 device_index: int = 0):
        self._library_path_arg = library_path
        self._injected = library
        self._lib: Any = library
        self._lib_path: Path | None = None
        self._load_error: str | None = None
        self._device_index = int(device_index)
        self._lock = threading.Lock()
        self._handles: dict[int, _CudaHandle] = {}
        self._next_id = 1

    # -- library loading -------------------------------------------------------
    def _load_library(self):
        if self._lib is not None:
            return self._lib
        if self._injected is not None:
            self._lib = self._injected
            return self._lib
        errors = []
        candidates = _candidate_libraries(self._library_path_arg)
        # atlas/_native holds the bridge-built copy used by native_bridge.
        candidates.append(Path(__file__).resolve().parent.parent / "_native" / "atlas_core.dll")
        for cand in candidates:
            if cand.is_file():
                try:
                    lib = ctypes.CDLL(str(cand))
                    lib.atlas_core_abi_version.restype = ctypes.c_uint32
                    lib.atlas_core_abi_version.argtypes = []
                    self._lib, self._lib_path = lib, cand
                    return lib
                except OSError as exc:
                    errors.append(f"{cand}: {exc}")
        self._load_error = "; ".join(errors) or "no atlas_core library found"
        return None

    def _abi_version(self) -> int | None:
        lib = self._load_library()
        if lib is None or not hasattr(lib, "atlas_core_abi_version"):
            return None
        try:
            return int(lib.atlas_core_abi_version())
        except Exception:
            return None

    def _ffi_present(self) -> dict[str, bool]:
        lib = self._load_library()
        if lib is None:
            return {s: False for s in FFI_SYMBOLS}
        return {s: hasattr(lib, s) for s in FFI_SYMBOLS}

    def _device_count(self) -> int | None:
        lib = self._load_library()
        fn = getattr(lib, "atlas_cuda_device_count", None) if lib is not None else None
        if fn is None:
            return None
        try:
            if isinstance(lib, ctypes.CDLL):
                fn.restype = ctypes.c_int
                fn.argtypes = []
            return int(fn())
        except Exception:
            return None

    # -- ExecutionBackend ABC ----------------------------------------------------
    def name(self) -> str:
        return "native-cuda"

    def device_info(self) -> dict[str, Any]:
        ffi = self._ffi_present()
        return {
            "name": self.name(),
            "device": f"cuda:{self._device_index}",
            "device_index": self._device_index,
            "cuda_device_count": self._device_count(),
            "library_path": str(self._lib_path) if self._lib_path else None,
            "abi_version": self._abi_version(),
            "abi_supported": ABI_SUPPORTED,
            "ffi_symbols": ffi,
            "ffi_available": all(ffi.values()),
            "load_error": self._load_error,
            "pytorch_required": False,
            "live_handles": sum(1 for h in self._handles.values() if not h.unloaded),
        }

    def is_available(self) -> bool:
        if self._abi_version() != ABI_SUPPORTED:
            return False
        return all(self._ffi_present().values())

    # -- native call adapters ------------------------------------------------------
    def _native_load(self, source: TensorSource, profile: dict) -> Any:
        lib = self._load_library()
        try:
            tensors = source.list_tensors()
            path_hint = tensors[0].shard_path if tensors else source.format_name()
        except Exception:
            path_hint = source.format_name()
        if isinstance(lib, ctypes.CDLL):
            fn = lib.atlas_cuda_load
            fn.restype = ctypes.c_void_p
            fn.argtypes = [ctypes.c_char_p]
            return fn(str(path_hint).encode())
        return lib.atlas_cuda_load(str(path_hint), json.dumps(profile, sort_keys=True))

    def _native_forward(self, native_handle: Any, token_ids: list[int]) -> list:
        lib = self._load_library()
        if isinstance(lib, ctypes.CDLL):
            fn = lib.atlas_cuda_forward
            fn.restype = ctypes.c_int
            fn.argtypes = [ctypes.c_void_p, ctypes.c_uint32, ctypes.c_size_t,
                           ctypes.POINTER(ctypes.c_float), ctypes.c_size_t]
            vocab = 256
            vocab_fn = getattr(lib, "atlas_cuda_vocab_size", None)
            if vocab_fn is not None:
                vocab_fn.restype = ctypes.c_size_t
                vocab_fn.argtypes = [ctypes.c_void_p]
                vocab = int(vocab_fn(native_handle)) or 256
            out = (ctypes.c_float * vocab)()
            last: list[float] = []
            for pos, tok in enumerate(token_ids):
                rc = fn(native_handle, ctypes.c_uint32(int(tok) & 0xFFFFFFFF),
                        ctypes.c_size_t(pos), out, ctypes.c_size_t(vocab))
                if int(rc) != 0:
                    raise BackendFailureError(
                        cause=f"atlas_cuda_forward returned {int(rc)} for token {tok} at pos {pos}")
                last = list(out)
            return last
        result = lib.atlas_cuda_forward(native_handle, list(token_ids))
        if result is None:
            raise BackendFailureError(cause="atlas_cuda_forward returned None")
        return [int(x) for x in result]

    def _native_unload(self, native_handle: Any) -> None:
        lib = self._load_library()
        if native_handle is None or lib is None or not hasattr(lib, "atlas_cuda_unload"):
            return
        if isinstance(lib, ctypes.CDLL):
            fn = lib.atlas_cuda_unload
            fn.restype = None
            fn.argtypes = [ctypes.c_void_p]
            fn(native_handle)
        else:
            lib.atlas_cuda_unload(native_handle)

    # -- lifecycle -------------------------------------------------------------------
    def load_model(self, source: TensorSource, profile: dict[str, Any]) -> _CudaHandle:
        if not isinstance(source, TensorSource):
            raise TypeError(f"source must be a TensorSource, got {type(source).__name__}")
        if not isinstance(profile, dict):
            raise TypeError(f"profile must be a dict, got {type(profile).__name__}")
        device = str(profile.get("device", f"cuda:{self._device_index}"))
        if device not in ("cuda", "auto") and not device.startswith("cuda:"):
            raise ValueError(f"NativeCudaBackend runs on CUDA, profile device={device!r}")
        if not source.list_tensors():
            raise ValueError("cannot load a model with zero tensors")
        with self._lock:
            handle_id = self._next_id
            self._next_id += 1
        handle = _CudaHandle(handle_id=handle_id, source=source, profile=dict(profile))
        if self.is_available():
            handle.native_handle = self._native_load(source, profile)
            if not handle.native_handle:
                raise BackendFailureError(cause="atlas_cuda_load returned a null handle")
        self._handles[handle_id] = handle
        return handle

    def _live_handle(self, handle: Any) -> _CudaHandle:
        handle_id = getattr(handle, "handle_id", None)
        live = self._handles.get(handle_id) if handle_id is not None else None
        if live is None or live is not handle:
            raise ValueError(f"unknown handle: {handle!r}")
        if live.unloaded:
            raise ValueError(f"handle {handle_id} has been unloaded")
        return live

    def unload_model(self, handle: Any) -> None:
        live = self._live_handle(handle)
        self._native_unload(live.native_handle)
        live.native_handle = None
        live.unloaded = True

    def forward(self, handle: Any, token_ids: list[int], kv_cache: Any = None) -> list:
        live = self._live_handle(handle)
        if not token_ids:
            raise ValueError("token_ids must be non-empty")
        if any(not isinstance(t, int) or isinstance(t, bool) for t in token_ids):
            raise TypeError("token_ids must be ints")
        if not self.is_available():
            raise BackendFailureError(
                cause="native CUDA FFI unavailable (atlas_cuda_* symbols missing) — "
                      "refusing to fabricate inference")
        return self._native_forward(live.native_handle, list(token_ids))
