"""Cross-vendor IQ4_XS WGSL GEMV accuracy versus independent CPU oracle."""
from __future__ import annotations

import struct
from pathlib import Path
import sys

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from atlas.silicon.ref_dequant import dequantize_iq4_xs
from atlas.silicon.wgpu_driver import WgpuComputeDriver, get_wgpu_driver
from atlas.silicon.wgpu.kernels.iq4_xs_wgsl import iq4_xs_gemv


def packed_fixture(seed: int, *, rows: int = 3, k: int = 512) -> tuple[bytes, np.ndarray]:
    if k <= 0 or k % 256:
        raise ValueError("fixture width must be a positive multiple of 256")
    rng = np.random.default_rng(seed)
    packed = np.zeros((rows, k // 256, 136), dtype=np.uint8)
    for row in range(rows):
        for block in range(k // 256):
            data = packed[row, block]
            struct.pack_into("<e", data, 0, 0.0005 + 0.0001 * row + 0.00005 * block)
            struct.pack_into("<H", data, 2, int(rng.integers(0, 65536)))
            data[4:8] = rng.integers(0, 256, size=4, dtype=np.uint8)
            data[8:] = rng.integers(0, 256, size=128, dtype=np.uint8)
    vector = rng.normal(0, 0.025, size=k).astype(np.float32)
    return packed.tobytes(), vector


def cpu_oracle(raw: bytes, vector: np.ndarray, rows: int, k: int) -> np.ndarray:
    matrix = np.asarray(dequantize_iq4_xs(raw), dtype=np.float32).reshape(rows, k)
    return matrix @ vector


def vulkan_adapters() -> dict[str, object]:
    selected = {}
    for info in WgpuComputeDriver.list_adapters():
        if info.backend_type.casefold() != "vulkan":
            continue
        key = ("NVIDIA" if "nvidia" in (info.vendor + info.device).casefold() else
               "Intel" if "intel" in (info.vendor + info.device).casefold() else None)
        if key:
            selected.setdefault(key, info)
    return selected


def test_iq4_xs_gemv_matches_independent_oracle_on_nvidia_and_intel_vulkan():
    adapters = vulkan_adapters()
    if not adapters:
        pytest.skip("NVIDIA/Intel Vulkan adapters are not present")
    observed = set()
    for vendor, info in sorted(adapters.items()):
        driver = get_wgpu_driver(adapter_index=info.index, prefer_backend="Vulkan")
        assert driver.info.index == info.index
        for seed in (174_001, 174_002):
            raw, vector = packed_fixture(seed)
            expected = cpu_oracle(raw, vector, rows=3, k=512)
            actual = iq4_xs_gemv(raw, vector, rows=3, k=512, driver=driver)
            np.testing.assert_allclose(actual, expected, rtol=2e-5, atol=2e-4,
                                       err_msg=f"{vendor} {info.device} Vulkan seed={seed}")
            assert actual.shape == (3,) and np.isfinite(actual).all()
            observed.add(vendor)
            print(f"[SILICON-174 PASS] {vendor} {info.device} Vulkan seed={seed} "
                  f"max_abs_diff={np.max(np.abs(actual-expected)):.3e}")
    assert observed == set(adapters)


def test_cpu_oracle_and_fixture_cover_two_superblocks_per_row():
    raw, vector = packed_fixture(174_003)
    assert len(raw) == 3 * 2 * 136
    expected = cpu_oracle(raw, vector, rows=3, k=512)
    assert expected.shape == (3,) and np.isfinite(expected).all()


def main():
    test_cpu_oracle_and_fixture_cover_two_superblocks_per_row()
    test_iq4_xs_gemv_matches_independent_oracle_on_nvidia_and_intel_vulkan()
    print("SILICON-174 PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
