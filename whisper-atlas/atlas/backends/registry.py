"""ATLAS-127: backend registry & auto-selector.

Registers the ``cpu-native`` and ``torch-cuda`` backends, probes each one's
real availability, and selects the best backend for a profile:

* ``prefer="cuda"`` / ``"auto"`` -> torch-cuda when it probes available,
  otherwise **clean fallback to cpu-native** (the acceptance test: CUDA
  disabled still selects cpu-native without raising).
* ``prefer="cpu"`` -> cpu-native.
* ``strict=True`` -> raise ``NoAvailableBackendError`` when the selected
  preference and its fallback both probe unavailable, instead of silently
  handing back a backend that cannot run.

Availability is probed, never assumed: torch-cuda requires an importable
torch with ``cuda.is_available()`` (and is force-disabled by
``ATLAS_DISABLE_CUDA=1``); cpu-native delegates to ``CpuNativeBackend``'s
own FFI/ABI probe. If a future ``atlas.backends.torch_cuda`` module lands,
it is used directly when importable.
"""
from __future__ import annotations

import importlib
import importlib.util
import os
from typing import Any

from atlas.backends.cpu_native import CpuNativeBackend
from atlas.backends.native_cuda import NativeCudaBackend
from atlas.errors import AtlasError
from atlas.interfaces import ExecutionBackend


class NoAvailableBackendError(AtlasError):
    def __init__(self, cause=None):
        super().__init__(code="NO_BACKEND_AVAILABLE", subsystem="BACKEND",
                         message="No available execution backend for the requested profile.",
                         cause=cause)


class _UnavailableTorchCuda(ExecutionBackend):
    """Registered torch-cuda stand-in used only while torch/CUDA is absent.

    ``is_available()`` is honestly False and load/forward raise; the registry
    falls back to cpu-native. This is a probe result, not a fake backend.
    """

    def __init__(self, reason: str):
        self._reason = reason

    def name(self) -> str:
        return "torch-cuda"

    def device_info(self) -> dict[str, Any]:
        return {"name": self.name(), "device": "cuda", "available": False,
                "unavailable_reason": self._reason, "pytorch_required": True}

    def is_available(self) -> bool:
        return False

    def load_model(self, source, profile):
        raise RuntimeError(f"torch-cuda unavailable: {self._reason}")

    def unload_model(self, handle):
        raise RuntimeError(f"torch-cuda unavailable: {self._reason}")

    def forward(self, handle, token_ids, kv_cache=None):
        raise RuntimeError(f"torch-cuda unavailable: {self._reason}")


def probe_torch_cuda() -> ExecutionBackend:
    """Return a real torch-cuda backend if one is importable+available, else
    an honest unavailable stand-in carrying the reason."""
    if os.environ.get("ATLAS_DISABLE_CUDA", "").lower() in ("1", "true", "yes"):
        return _UnavailableTorchCuda("disabled via ATLAS_DISABLE_CUDA")
    # Prefer the real Epic-7 backend module when it exists.
    try:
        mod = importlib.import_module("atlas.backends.torch_cuda")
        cls = getattr(mod, "TorchCudaBackend", None) or getattr(mod, "TorchCUDABackend", None)
        if cls is not None:
            backend = cls()
            if backend.is_available():
                return backend
            return _UnavailableTorchCuda("torch_cuda backend present but reports unavailable")
    except Exception:
        pass
    if importlib.util.find_spec("torch") is None:
        return _UnavailableTorchCuda("torch is not installed")
    try:
        import torch
        if not torch.cuda.is_available():
            return _UnavailableTorchCuda("torch.cuda.is_available() is False")
        # Torch + CUDA exist, but the ATLAS torch-cuda backend module has not
        # landed yet: report unavailable rather than inventing one here.
        return _UnavailableTorchCuda(
            "torch+CUDA present but atlas.backends.torch_cuda is not built yet")
    except Exception as exc:  # import/initialisation failure is data, not a crash
        return _UnavailableTorchCuda(f"torch probe failed: {exc}")


class BackendRegistry:
    def __init__(self):
        self._backends: dict[str, ExecutionBackend] = {}

    def register(self, backend: ExecutionBackend, *, replace: bool = False) -> ExecutionBackend:
        if not isinstance(backend, ExecutionBackend):
            raise TypeError(f"backend must implement ExecutionBackend, got {type(backend).__name__}")
        name = backend.name()
        if name in self._backends and not replace:
            raise ValueError(f"backend {name!r} already registered (pass replace=True to override)")
        self._backends[name] = backend
        return backend

    def get(self, name: str) -> ExecutionBackend:
        try:
            return self._backends[name]
        except KeyError:
            raise KeyError(f"no backend registered as {name!r}; have {self.names()}") from None

    def names(self) -> list[str]:
        return sorted(self._backends)

    def __contains__(self, name: str) -> bool:
        return name in self._backends

    def probe_all(self) -> dict[str, dict[str, Any]]:
        out: dict[str, dict[str, Any]] = {}
        for name, backend in sorted(self._backends.items()):
            try:
                available = bool(backend.is_available())
                info = backend.device_info()
            except Exception as exc:  # a broken probe is reported, not hidden
                available, info = False, {"probe_error": str(exc)}
            out[name] = {"name": name, "available": available, "device_info": info}
        return out

    def select(self, profile: dict[str, Any] | None = None, *, prefer: str | None = None,
               strict: bool = False) -> ExecutionBackend:
        """Pick a backend for a profile (``prefer``: cuda/cpu/auto)."""
        profile = dict(profile or {})
        pref = (prefer or profile.get("prefer") or profile.get("device") or "auto").lower()
        if pref in ("cuda", "gpu"):
            pref = "cuda"
        elif pref in ("cpu", "cpu-native"):
            pref = "cpu"
        elif pref != "auto":
            raise ValueError(f"unknown backend preference {pref!r} (expected cuda/cpu/auto)")
        probe = self.probe_all()
        cuda_ok = bool(probe.get("torch-cuda", {}).get("available"))
        native_ok = bool(probe.get("native-cuda", {}).get("available"))
        cpu_ok = bool(probe.get("cpu-native", {}).get("available"))
        if pref == "cpu":
            chosen = "cpu-native"
        elif cuda_ok:
            chosen = "torch-cuda"
        elif native_ok:
            chosen = "native-cuda"
        else:
            chosen = "cpu-native"  # clean fallback when CUDA is disabled/absent
        backend = self.get(chosen)
        if strict and not probe[chosen]["available"]:
            for other in ("torch-cuda", "native-cuda", "cpu-native"):
                if other != chosen and probe.get(other, {}).get("available"):
                    backend = self.get(other)
                    break
            else:
                raise NoAvailableBackendError(cause=f"preference={pref}, probe={ {k: v['available'] for k, v in probe.items()} }")
        return backend

    # Alias matching the ticket's "select best backend per profile" wording.
    select_best = select

    def register_defaults(self) -> "BackendRegistry":
        self.register(CpuNativeBackend())
        self.register(NativeCudaBackend())
        self.register(probe_torch_cuda())
        try:
            from atlas.native.cutover.native_backend_plugin import NativeBackendPlugin
            self.register(NativeBackendPlugin(), replace=True)
        except Exception:
            pass
        return self


def default_registry() -> BackendRegistry:
    """Registry with cpu-native + native-cuda + torch-cuda registered/probed on demand."""
    return BackendRegistry().register_defaults()
