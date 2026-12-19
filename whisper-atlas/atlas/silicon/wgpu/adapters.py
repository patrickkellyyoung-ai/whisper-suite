"""Strict multi-vendor adapter enumeration and initialized driver selection."""
from __future__ import annotations

from pathlib import Path
import sys

if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from atlas.silicon.wgpu_driver import (
    WgpuAdapterInfo, WgpuComputeDriver, get_wgpu_driver,
)

_BACKENDS = {"auto": None, "wgpu": None, "vulkan": "Vulkan", "dx12": "D3D12",
             "d3d12": "D3D12", "metal": "Metal", "opengl": "OpenGL"}


class AdapterUnavailable(RuntimeError):
    """No enumerated adapter satisfies all explicitly requested constraints."""


def enumerate_adapters() -> tuple[WgpuAdapterInfo, ...]:
    """Return real driver identities without merging different API adapters."""
    return tuple(WgpuComputeDriver.list_adapters())


def select_adapter(
    backend: str = "auto", *, index: int | None = None, vendor: str | None = None,
    allow_cpu: bool = True,
) -> WgpuAdapterInfo:
    key = backend.lower()
    if key not in _BACKENDS:
        raise ValueError(f"unsupported wgpu backend: {backend}")
    if index is not None and (isinstance(index, bool) or not isinstance(index, int) or index < 0):
        raise ValueError("adapter index must be a nonnegative integer")
    if vendor is not None and not vendor.strip():
        raise ValueError("vendor must not be empty")
    api = _BACKENDS[key]
    match_vendor = vendor.strip().casefold() if vendor is not None else None
    candidates = [
        item for item in enumerate_adapters()
        if (index is None or item.index == index)
        and (api is None or item.backend_type.casefold() == api.casefold())
        and (allow_cpu or item.adapter_type.upper() != "CPU")
        and (match_vendor is None or match_vendor in item.vendor.casefold()
             or match_vendor in item.device.casefold())
    ]
    if not candidates:
        raise AdapterUnavailable(
            f"requested backend={backend}, index={index}, vendor={vendor}, "
            f"allow_cpu={allow_cpu} unavailable"
        )
    candidates.sort(key=lambda item: (
        item.adapter_type.upper() == "CPU",
        item.backend_type != "Vulkan" if api is None else False,
        item.adapter_type != "DiscreteGPU",
        item.index,
    ))
    return candidates[0]


def open_adapter(
    backend: str = "auto", *, index: int | None = None, vendor: str | None = None,
    allow_cpu: bool = True,
) -> WgpuComputeDriver:
    chosen = select_adapter(backend, index=index, vendor=vendor, allow_cpu=allow_cpu)
    driver = get_wgpu_driver(adapter_index=chosen.index, prefer_backend=chosen.backend_type)
    if driver.info != chosen:
        raise AdapterUnavailable("adapter enumeration changed during selection; re-enumerate before retrying")
    return driver


def main() -> int:
    import pytest

    tests = Path(__file__).resolve().parents[3] / "tests" / "silicon" / "test_silicon_151_adapters.py"
    result = pytest.main([str(tests), "-q", "-s", "-p", "no:cacheprovider"])
    if result == pytest.ExitCode.OK:
        print("SILICON_151_ADAPTERS_PASS")
    return int(result)


if __name__ == "__main__":
    raise SystemExit(main())
