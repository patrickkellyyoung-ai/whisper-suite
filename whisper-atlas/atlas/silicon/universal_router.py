"""Universal ATLAS compute backend selection with real vector-add execution.

The router probes optional providers lazily and prefers CUDA, HIP, Metal,
wgpu (Vulkan/DX12/Metal), then NumPy CPU. It never requires llama.cpp. The
small shared operation is intentionally concrete: callers can verify a chosen
device with actual arithmetic instead of a capability flag alone.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Protocol, Sequence, runtime_checkable

import numpy as np

BACKEND_ORDER = ("cuda", "hip", "metal", "wgpu", "cpu")


class BackendUnavailable(RuntimeError):
    """Raised when an explicitly requested backend cannot be selected."""


@dataclass(frozen=True)
class BackendInfo:
    name: str
    device: str
    api: str
    adapter_type: str = ""


@runtime_checkable
class SiliconBackend(Protocol):
    """Common API implemented by all compute providers."""

    @property
    def info(self) -> BackendInfo: ...

    def vector_add(self, left: Any, right: Any) -> np.ndarray: ...


def _vectors(left: Any, right: Any) -> tuple[np.ndarray, np.ndarray]:
    a = np.asarray(left, dtype=np.float32)
    b = np.asarray(right, dtype=np.float32)
    if a.ndim != 1 or b.ndim != 1:
        raise ValueError("vector_add expects one-dimensional inputs")
    if a.shape != b.shape:
        raise ValueError(f"vector lengths differ: {a.size} != {b.size}")
    return np.ascontiguousarray(a), np.ascontiguousarray(b)


class CpuBackend:
    """NumPy CPU implementation; always available as the final fallback."""

    @property
    def info(self) -> BackendInfo:
        return BackendInfo("cpu", "host CPU", "NumPy")

    def vector_add(self, left: Any, right: Any) -> np.ndarray:
        a, b = _vectors(left, right)
        return np.add(a, b, dtype=np.float32)


class TorchBackend:
    """PyTorch device implementation for CUDA, ROCm/HIP, or Apple MPS."""

    def __init__(self, name: str, device: str) -> None:
        import torch

        self._torch = torch
        self._device = device
        if name not in ("cuda", "hip", "metal"):
            raise ValueError(f"unsupported torch provider: {name}")
        self._info = BackendInfo(name, device, "PyTorch")

    @property
    def info(self) -> BackendInfo:
        return self._info

    def vector_add(self, left: Any, right: Any) -> np.ndarray:
        a, b = _vectors(left, right)
        torch = self._torch
        ta = torch.from_numpy(a).to(self._device)
        tb = torch.from_numpy(b).to(self._device)
        return (ta + tb).to("cpu").numpy().astype(np.float32, copy=False)


_VECTOR_ADD_WGSL = r"""
@group(0) @binding(0) var<storage, read> lhs: array<f32>;
@group(0) @binding(1) var<storage, read> rhs: array<f32>;
@group(0) @binding(2) var<storage, read_write> result: array<f32>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let index = gid.x;
    if (index < arrayLength(&lhs)) {
        result[index] = lhs[index] + rhs[index];
    }
}
"""


class WgpuBackend:
    """WGSL vector addition on a selected live wgpu adapter."""

    def __init__(self, adapter_index: int, *, prefer_backend: str = "Vulkan") -> None:
        from atlas.silicon.wgpu_driver import get_wgpu_driver

        self._driver = get_wgpu_driver(adapter_index=adapter_index, prefer_backend=prefer_backend)
        info = self._driver.info
        self._info = BackendInfo(
            "wgpu", info.device, info.backend_type, info.adapter_type
        )
        self._pipeline = self._driver.compile_compute(_VECTOR_ADD_WGSL)

    @property
    def info(self) -> BackendInfo:
        return self._info

    def vector_add(self, left: Any, right: Any) -> np.ndarray:
        a, b = _vectors(left, right)
        if not a.size:
            return np.empty(0, dtype=np.float32)
        output = self._driver.create_empty_storage_buffer(a.nbytes)
        lhs = self._driver.create_storage_buffer(a)
        rhs = self._driver.create_storage_buffer(b)
        self._driver.dispatch(self._pipeline, [lhs, rhs, output], ((a.size + 63) // 64, 1, 1))
        return self._driver.read_buffer(output, np.float32, (a.size,))


@dataclass(frozen=True)
class Discovery:
    backends: tuple[SiliconBackend, ...]
    errors: tuple[str, ...]


def discover_backends(*, include_cpu: bool = True, probe_wgpu: bool = True) -> Discovery:
    """Discover usable providers in deterministic priority order.

    Optional providers are imported only during discovery. Failures are
    recorded for diagnostics while discovery continues to the next provider.
    Each accepted provider has completed its device/context initialization.
    """
    found: list[SiliconBackend] = []
    errors: list[str] = []

    try:
        import torch

        try:
            if torch.cuda.is_available():
                if getattr(torch.version, "hip", None):
                    found.append(TorchBackend("hip", "cuda:0"))
                else:
                    found.append(TorchBackend("cuda", "cuda:0"))
        except Exception as exc:
            errors.append(f"torch CUDA/HIP probe: {type(exc).__name__}: {exc}")
        try:
            mps = getattr(getattr(torch, "backends", None), "mps", None)
            if mps is not None and mps.is_available():
                found.append(TorchBackend("metal", "mps"))
        except Exception as exc:
            errors.append(f"torch MPS probe: {type(exc).__name__}: {exc}")
    except Exception as exc:
        errors.append(f"PyTorch provider probe: {type(exc).__name__}: {exc}")

    if probe_wgpu:
        try:
            from atlas.silicon.wgpu_driver import WgpuComputeDriver

            adapters = WgpuComputeDriver.list_adapters()
            for adapter in adapters:
                if adapter.adapter_type.upper() == "CPU":
                    continue
                try:
                    found.append(WgpuBackend(adapter.index, prefer_backend=adapter.backend_type))
                except Exception as exc:
                    errors.append(
                        f"wgpu {adapter.backend_type} {adapter.device}: {type(exc).__name__}: {exc}"
                    )
        except Exception as exc:
            errors.append(f"wgpu provider probe: {type(exc).__name__}: {exc}")

    if include_cpu:
        found.append(CpuBackend())
    found.sort(key=lambda backend: BACKEND_ORDER.index(backend.info.name))
    return Discovery(tuple(found), tuple(errors))


class BackendRouter:
    """Select a usable backend and expose a stable vector-add operation."""

    def __init__(
        self,
        preferred: str | None = None,
        *,
        allow_fallback: bool = True,
        backends: Sequence[SiliconBackend] | None = None,
    ) -> None:
        if preferred is not None and preferred not in BACKEND_ORDER:
            raise ValueError(f"unknown backend {preferred!r}; choose from {', '.join(BACKEND_ORDER)}")
        discovery = Discovery(tuple(backends), ()) if backends is not None else discover_backends()
        self.backends = discovery.backends
        self.errors = discovery.errors
        if not self.backends:
            raise BackendUnavailable("no Silicon backends are usable")

        ordered = list(self.backends)
        if preferred:
            matches = [item for item in ordered if item.info.name == preferred]
            if matches:
                self.selected = matches[0]
                return
            if not allow_fallback:
                details = "; ".join(self.errors) or "provider unavailable"
                raise BackendUnavailable(f"requested {preferred} backend unavailable: {details}")
            later = [name for name in BACKEND_ORDER if name != preferred]
            fallback = next((item for name in later for item in ordered if item.info.name == name), None)
            if fallback is None:
                raise BackendUnavailable(f"no fallback available for requested {preferred} backend")
            self.selected = fallback
            return
        self.selected = ordered[0]

    @property
    def info(self) -> BackendInfo:
        return self.selected.info

    @property
    def available(self) -> tuple[BackendInfo, ...]:
        return tuple(backend.info for backend in self.backends)

    def vector_add(self, left: Any, right: Any) -> np.ndarray:
        return self.selected.vector_add(left, right)


def get_backend(preferred: str | None = None, *, allow_fallback: bool = True) -> BackendRouter:
    """Convenience factory returning a configured router."""
    return BackendRouter(preferred, allow_fallback=allow_fallback)


def main() -> int:
    """Run the live hardware acceptance tests and print the sealed-run token."""
    from pathlib import Path

    import pytest

    test_file = Path(__file__).resolve().parents[2] / "tests" / "silicon" / "test_silicon_192_universal_router.py"
    result = pytest.main([str(test_file), "-q", "-s", "-p", "no:cacheprovider"])
    if result == pytest.ExitCode.OK:
        print("SILICON_192_UNIVERSAL_ROUTER_PASS")
    return int(result)


if __name__ == "__main__":
    raise SystemExit(main())
