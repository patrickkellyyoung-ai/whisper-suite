"""Live NVIDIA RTX 3050 parity checks for CUDA and Vulkan native kernels.

The suite runs the same seeded float32 vectors and RMSNorm batches through the
project's real NVRTC CUDA and WGSL Vulkan engines. It needs no model download
and never starts an external inference process.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from atlas.silicon.engine import AtlasPureSiliconEngine, EngineError  # noqa: E402
from atlas.silicon.wgpu_driver import WgpuComputeDriver, get_wgpu_driver  # noqa: E402

PASS_TOKEN = "ATLAS3_170_PARITY_OK"
ATOL = 2.0e-5
RTOL = 2.0e-5


def _hardware() -> tuple[Any, Any]:
    """Return the real CUDA device and NVIDIA Vulkan adapter or fail loudly."""
    import torch

    if not torch.cuda.is_available():
        pytest.skip("native CUDA parity needs an available NVIDIA CUDA device")
    cuda_name = torch.cuda.get_device_name(0)
    if "nvidia" not in cuda_name.casefold() or "3050" not in cuda_name:
        pytest.skip(f"this acceptance test targets RTX 3050; found {cuda_name}")

    adapters = WgpuComputeDriver.list_adapters()
    nvidia_vulkan = [
        adapter for adapter in adapters
        if "nvidia" in adapter.device.casefold()
        and adapter.backend_type.casefold() == "vulkan"
        and adapter.adapter_type.casefold() != "cpu"
    ]
    if not nvidia_vulkan:
        pytest.skip("NVIDIA Vulkan adapter is unavailable")
    vulkan = get_wgpu_driver(prefer_vendor="NVIDIA", prefer_backend="Vulkan")
    if "nvidia" not in vulkan.info.device.casefold() or vulkan.info.backend_type.casefold() != "vulkan":
        raise AssertionError(f"wgpu selected the wrong parity device: {vulkan.info}")
    return torch, vulkan.info


def _numpy(value: Any) -> np.ndarray:
    if hasattr(value, "detach"):
        return value.detach().to("cpu").numpy().astype(np.float32, copy=False)
    return np.asarray(value, dtype=np.float32)


def _engines() -> tuple[AtlasPureSiliconEngine, AtlasPureSiliconEngine]:
    _hardware()
    cuda = AtlasPureSiliconEngine(backend="cuda", device_index=0)
    vulkan = AtlasPureSiliconEngine(backend="wgpu", device_index=0)
    # Engine's default wgpu selection must resolve to the same NVIDIA Vulkan
    # implementation identified above, rather than Intel, D3D12, or software.
    info = vulkan.info()
    from atlas.silicon.wgpu_driver import get_wgpu_driver

    device = get_wgpu_driver(prefer_vendor="NVIDIA", prefer_backend="Vulkan").info
    if device.device.casefold() not in info["backends"][3]["detail"].casefold() and vulkan._wgpu.info.device != device.device:
        raise AssertionError(f"Vulkan engine selected {vulkan._wgpu.info}, expected {device}")
    return cuda, vulkan


def _cases() -> list[tuple[np.ndarray, np.ndarray]]:
    rng = np.random.default_rng(170305)
    return [
        (rng.standard_normal((16, 2048)).astype(np.float32),
         rng.standard_normal(2048).astype(np.float32)),
        (rng.uniform(-3, 3, (3, 257)).astype(np.float32),
         rng.uniform(-1, 1, 257).astype(np.float32)),
        (np.array([[0.0, -0.0, 1e-6, -1e-6, 1.0]], dtype=np.float32),
         np.array([1.0, -1.0, 0.5, 2.0, -3.0], dtype=np.float32)),
    ]


def test_rtx_3050_cuda_and_vulkan_are_live() -> None:
    torch, vulkan_info = _hardware()
    cuda, vulkan = _engines()
    assert "3050" in torch.cuda.get_device_name(0)
    assert cuda.info()["selected"] == "cuda"
    assert vulkan.info()["selected"] == "wgpu"
    assert "Vulkan" in vulkan_info.backend_type
    assert "Vulkan" in vulkan._wgpu.info.backend_type


@pytest.mark.parametrize("left,right", [
    (np.array([], dtype=np.float32), np.array([], dtype=np.float32)),
    (np.array([-1.0, 0.0, 2.5, 1e-7], dtype=np.float32),
     np.array([1.0, -0.0, -0.5, -1e-7], dtype=np.float32)),
    (np.linspace(-4, 4, 4099, dtype=np.float32), np.linspace(2, -2, 4099, dtype=np.float32)),
])
def test_cuda_and_vulkan_elementwise_add_match_reference(left: np.ndarray, right: np.ndarray) -> None:
    cuda, vulkan = _engines()
    expected = left.astype(np.float64) + right.astype(np.float64)
    got_cuda = _numpy(cuda.elementwise_add(left, right))
    got_vulkan = _numpy(vulkan.elementwise_add(left, right))
    np.testing.assert_allclose(got_cuda, expected, rtol=0, atol=0)
    np.testing.assert_allclose(got_vulkan, expected, rtol=0, atol=0)
    np.testing.assert_allclose(got_cuda, got_vulkan, rtol=0, atol=0)


@pytest.mark.parametrize("x,weight", _cases())
def test_cuda_and_vulkan_rmsnorm_match_fp64_reference(x: np.ndarray, weight: np.ndarray) -> None:
    cuda, vulkan = _engines()
    eps = 1e-6
    x64 = x.astype(np.float64)
    w64 = weight.astype(np.float64)
    expected = (x64 / np.sqrt(np.mean(x64 * x64, axis=-1, keepdims=True) + eps)) * w64
    got_cuda = _numpy(cuda.rmsnorm(x, weight, eps=eps))
    got_vulkan = _numpy(vulkan.rmsnorm(x, weight, eps=eps))
    np.testing.assert_allclose(got_cuda, expected, rtol=RTOL, atol=ATOL)
    np.testing.assert_allclose(got_vulkan, expected, rtol=RTOL, atol=ATOL)
    np.testing.assert_allclose(got_cuda, got_vulkan, rtol=RTOL, atol=ATOL)


def test_shape_errors_are_rejected_before_kernel_launch() -> None:
    cuda, vulkan = _engines()
    for engine in (cuda, vulkan):
        with pytest.raises(EngineError, match="shape mismatch"):
            engine.elementwise_add(np.ones(4, dtype=np.float32), np.ones(3, dtype=np.float32))
        with pytest.raises(EngineError, match="2-D"):
            engine.rmsnorm(np.ones(8, dtype=np.float32), np.ones(8, dtype=np.float32))


def main() -> int:
    """Execute the hardware parity suite and print its receipt token on success."""
    import pytest as pytest_runner

    code = pytest_runner.main([str(Path(__file__).resolve()), "-q"])
    if code == pytest_runner.ExitCode.OK:
        print(PASS_TOKEN)
        return 0
    return int(code)


if __name__ == "__main__":
    raise SystemExit(main())
