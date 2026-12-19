"""One WGSL dispatch for residual addition and stable RMSNorm, with both outputs."""
from __future__ import annotations

import logging
from pathlib import Path
import sys
from typing import Any

import numpy as np

if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[4]))

from atlas.silicon.wgpu.kernels.rmsnorm_wgsl import RMSNORM_WGSL, _prepare_norm
from atlas.silicon.wgpu_driver import WgpuComputeDriver

LOGGER = logging.getLogger(__name__)

FUSED_ADD_NORM_WGSL = (
    RMSNORM_WGSL
    .replace("@binding(3) var<uniform>", "@binding(4) var<uniform>")
    .replace("var<workgroup>",
             "@group(0) @binding(3) var<storage, read> residual: array<f32>;\n"
             "@group(0) @binding(5) var<storage, read_write> residual_sum: array<f32>;\n"
             "var<workgroup>", 1)
    .replace("input[base + col]", "(input[base + col] + residual[base + col])")
    .replace("out[base + col] =",
             "residual_sum[base + col] = input[base + col] + residual[base + col];\n"
             "        out[base + col] =")
)


def fused_add_norm(
    values: Any, residual: Any, weight: Any, *, eps: float = 1e-6, gemma: bool = False,
    driver: WgpuComputeDriver | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Return (normalized, residual_sum); addition and normalization run on the GPU."""
    x, w, params, driver = _prepare_norm(values, weight, eps=eps, gemma=gemma, driver=driver)
    r = np.asarray(residual, dtype=np.float32)
    if r.shape != x.shape or not np.isfinite(r).all():
        raise ValueError("residual must have the same shape and finite FP32 values")
    pipeline = driver.compile_compute(FUSED_ADD_NORM_WGSL)
    buffers = []
    try:
        buffers.append(driver.create_storage_buffer(np.ascontiguousarray(x)))
        buffers.append(driver.create_storage_buffer(np.ascontiguousarray(w)))
        buffers.append(driver.create_empty_storage_buffer(x.nbytes))
        buffers.append(driver.create_storage_buffer(np.ascontiguousarray(r)))
        buffers.append(driver.create_uniform_buffer(params))
        buffers.append(driver.create_empty_storage_buffer(x.nbytes))
        driver.dispatch(pipeline, buffers, (int(params["rows"][0]), 1, 1))
        normalized = driver.read_buffer(buffers[2], np.float32, x.shape)
        summed = driver.read_buffer(buffers[5], np.float32, x.shape)
        if not np.isfinite(normalized).all() or not np.isfinite(summed).all():
            LOGGER.error("Fused residual normalization overflowed FP32 on %s", driver.info.device)
            raise RuntimeError("fused residual normalization overflowed FP32")
        return normalized, summed
    finally:
        for buffer in buffers:
            buffer.destroy()


def main() -> int:
    import pytest

    tests = Path(__file__).resolve().parents[4] / "tests" / "silicon" / "test_silicon_177_fused_add_norm.py"
    result = pytest.main([str(tests), "-q", "-s", "-p", "no:cacheprovider"])
    if result == pytest.ExitCode.OK:
        print("SILICON_177_FUSED_ADD_NORM_PASS")
    return int(result)


if __name__ == "__main__":
    raise SystemExit(main())
