"""ATLAS-118: ``CpuNativeBackend`` — Python ``ExecutionBackend`` over the Rust FFI.

Wraps the ``atlas_core`` CPU backend (``atlas_cpu_load`` / ``atlas_cpu_forward``
/ ``atlas_cpu_unload``, ATLAS-117) behind the ``ExecutionBackend`` ABC from
``atlas/interfaces.py``, with no PyTorch anywhere in the path.

Honesty contract: the backend reports ``is_available()`` True only when the
native library actually loads, reports ABI version 1, and exposes all three
CPU FFI symbols. Until ATLAS-117 lands those symbols, the built DLL loads,
the ABI probe passes, and availability is reported False — ``forward`` then
raises instead of fabricating logits. Inference is never faked in Python.

Handle lifecycle: ``load_model`` validates the ``TensorSource`` and profile,
registers a handle, and (when the FFI is present) opens the native handle.
``forward`` requires a live handle and non-empty token ids. ``unload_model``
releases the native handle exactly once; a second unload, an unknown handle,
or a forward on an unloaded handle is an error, never a silent no-op.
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

from atlas.errors import AtlasError, BackendFailureError
from atlas.interfaces import ExecutionBackend, TensorSource

ROOT = Path(__file__).resolve().parents[2]
ABI_SUPPORTED = 1
FFI_SYMBOLS = ("atlas_cpu_load", "atlas_cpu_forward", "atlas_cpu_unload")


def _candidate_libraries(explicit: str | Path | None) -> list[Path]:
    out: list[Path] = []
    if explicit:
        out.append(Path(explicit))
    env = os.environ.get("ATLAS_CORE_DLL")
    if env:
        out.append(Path(env))
    out.extend([
        ROOT / "target" / "debug" / "atlas_core.dll",
        ROOT / "target" / "debug" / "libatlas_core.so",
        ROOT / "target" / "release" / "atlas_core.dll",
        ROOT / "atlas_core.dll",
    ])
    seen: list[Path] = []
    for p in out:
        if p not in seen:
            seen.append(p)
    return seen


@dataclass
class _Handle:
    handle_id: int
    source: TensorSource
    profile: dict[str, Any]
    native_handle: Any = None
    loaded_at: float = field(default_factory=time.time)
    unloaded: bool = False


class CpuNativeBackend(ExecutionBackend):
    """CPU execution backend backed by the Rust ``atlas_core`` C-ABI."""

    def __init__(self, library_path: str | Path | None = None, library: Any = None):
        self._library_path_arg = library_path
        self._injected = library
        self._lib: Any = library
        self._lib_path: Path | None = None
        self._load_error: str | None = None
        self._lock = threading.Lock()
        self._handles: dict[int, _Handle] = {}
        self._next_id = 1

    # -- library loading ----------------------------------------------------
    def _load_library(self):
        if self._lib is not None:
            return self._lib
        if self._injected is not None:
            self._lib = self._injected
            return self._lib
        errors = []
        for cand in _candidate_libraries(self._library_path_arg):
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
            fn = lib.atlas_core_abi_version
            # ctypes functions carry .value-indirection via call; plain
            # injected callables return the value directly.
            return int(fn())
        except Exception:
            return None

    def _ffi_present(self) -> dict[str, bool]:
        lib = self._load_library()
        if lib is None:
            return {s: False for s in FFI_SYMBOLS}
        return {s: hasattr(lib, s) for s in FFI_SYMBOLS}

    # -- ExecutionBackend ABC -------------------------------------------------
    def name(self) -> str:
        return "cpu-native"

    def device_info(self) -> dict[str, Any]:
        ffi = self._ffi_present()
        return {
            "name": self.name(),
            "device": "cpu",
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

    # -- native call adapters (ctypes.CDLL or injected test double) ---------
    def _native_load(self, source: TensorSource, profile: dict) -> Any:
        lib = self._load_library()
        # Preferred source path: TensorSource implementations in this project
        # expose shard_path on tensors; fall back to the format name.
        try:
            tensors = source.list_tensors()
            path_hint = tensors[0].shard_path if tensors else source.format_name()
        except Exception:
            path_hint = source.format_name()
        profile_json = json.dumps(profile, sort_keys=True)
        if isinstance(lib, ctypes.CDLL):
            # ATLAS-117 real ABI: atlas_cpu_load(const char* path) -> handle.
            fn = lib.atlas_cpu_load
            fn.restype = ctypes.c_void_p
            fn.argtypes = [ctypes.c_char_p]
            return fn(str(path_hint).encode())
        return lib.atlas_cpu_load(str(path_hint), profile_json)

    def _native_forward(self, native_handle: Any, token_ids: list[int]) -> list:
        lib = self._load_library()
        if isinstance(lib, ctypes.CDLL):
            # ATLAS-117 real ABI: atlas_cpu_forward(handle, token_id u32,
            # pos usize, out f32*, out_len) -> i32 (0 ok / -1 error), one
            # token per call. Returns the LAST token's logits (floats).
            fn = lib.atlas_cpu_forward
            fn.restype = ctypes.c_int
            fn.argtypes = [ctypes.c_void_p, ctypes.c_uint32, ctypes.c_size_t,
                           ctypes.POINTER(ctypes.c_float), ctypes.c_size_t]
            vocab = 256
            vocab_fn = getattr(lib, "atlas_cpu_vocab_size", None)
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
                        cause=f"atlas_cpu_forward returned {int(rc)} for token {tok} at pos {pos}")
                last = list(out)
            return last
        result = lib.atlas_cpu_forward(native_handle, list(token_ids))
        if result is None:
            raise BackendFailureError(cause="atlas_cpu_forward returned None")
        return [int(x) for x in result]

    def _native_unload(self, native_handle: Any) -> None:
        lib = self._load_library()
        if native_handle is None or lib is None or not hasattr(lib, "atlas_cpu_unload"):
            return
        if isinstance(lib, ctypes.CDLL):
            fn = lib.atlas_cpu_unload
            fn.restype = None
            fn.argtypes = [ctypes.c_void_p]
            fn(native_handle)
        else:
            lib.atlas_cpu_unload(native_handle)

    # -- lifecycle ------------------------------------------------------------
    def load_model(self, source: TensorSource, profile: dict[str, Any]) -> _Handle:
        if not isinstance(source, TensorSource):
            raise TypeError(f"source must be a TensorSource, got {type(source).__name__}")
        if not isinstance(profile, dict):
            raise TypeError(f"profile must be a dict, got {type(profile).__name__}")
        device = profile.get("device", "cpu")
        if device not in ("cpu", "auto"):
            raise ValueError(f"CpuNativeBackend runs on CPU, profile device={device!r}")
        tensors = source.list_tensors()
        if not tensors:
            raise ValueError("cannot load a model with zero tensors")
        with self._lock:
            handle_id = self._next_id
            self._next_id += 1
        handle = _Handle(handle_id=handle_id, source=source, profile=dict(profile))
        if self.is_available():
            handle.native_handle = self._native_load(source, profile)
            if not handle.native_handle:
                raise BackendFailureError(cause="atlas_cpu_load returned a null handle")
        self._handles[handle_id] = handle
        return handle

    def _live_handle(self, handle: Any) -> _Handle:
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

    def forward(self, handle: Any, token_ids: list[int], kv_cache: Any = None) -> list[int]:
        live = self._live_handle(handle)
        if not token_ids:
            raise ValueError("token_ids must be non-empty")
        if any(not isinstance(t, int) or isinstance(t, bool) for t in token_ids):
            raise TypeError("token_ids must be ints")
        if not self.is_available():
            raise BackendFailureError(
                cause="native CPU FFI unavailable (atlas_cpu_* symbols missing; "
                      "ATLAS-117 not built) — refusing to fabricate inference")
        return self._native_forward(live.native_handle, list(token_ids))
