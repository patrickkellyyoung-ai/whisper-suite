"""Measure real wgpu device-local bandwidth and FP32 arithmetic throughput."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np

_ROOT = Path(__file__).resolve().parents[3]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from atlas.silicon.wgpu_driver import WgpuAdapterInfo, WgpuComputeDriver, get_wgpu_driver

MEMORY_WGSL = r"""
struct Params { n: u32, _pad0: u32, _pad1: u32, _pad2: u32 };
@group(0) @binding(0) var<storage, read> a: array<f32>;
@group(0) @binding(1) var<storage, read> b: array<f32>;
@group(0) @binding(2) var<storage, read_write> out: array<f32>;
@group(0) @binding(3) var<uniform> params: Params;
@compute @workgroup_size(256)
fn memory_add(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = gid.x;
  if (i < params.n) { out[i] = a[i] + b[i]; }
}
"""

FLOPS_WGSL = r"""
struct Params { n: u32, iterations: u32, _pad0: u32, _pad1: u32 };
@group(0) @binding(0) var<storage, read> input: array<f32>;
@group(0) @binding(1) var<storage, read_write> out: array<f32>;
@group(0) @binding(2) var<uniform> params: Params;
@compute @workgroup_size(256)
fn fma_chain(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = gid.x;
  if (i >= params.n) { return; }
  var value = input[i];
  var step = 0u;
  loop {
    if (step >= params.iterations) { break; }
    value = value * 1.0000001 + 0.0000001;
    step = step + 1u;
  }
  out[i] = value;
}
"""


def validate_options(*, elements: int, repeats: int, fma_iterations: int) -> None:
    for name, value in (("elements", elements), ("repeats", repeats), ("fma_iterations", fma_iterations)):
        if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
            raise ValueError(f"{name} must be a positive integer")
    if elements > 2**31 - 1 or fma_iterations > 2**20 or repeats > 10000:
        raise ValueError("benchmark size exceeds safe supported bounds")


def calculate_metrics(*, elements: int, repeats: int, fma_iterations: int,
                      bandwidth_seconds: float, flops_seconds: float) -> dict[str, float]:
    validate_options(elements=elements, repeats=repeats, fma_iterations=fma_iterations)
    if any(not math.isfinite(t) or t <= 0 for t in (bandwidth_seconds, flops_seconds)):
        raise ValueError("elapsed durations must be finite and positive")
    bytes_moved = elements * 4 * 3 * repeats
    operations = elements * 2 * fma_iterations * repeats
    return {"effective_gb_s": bytes_moved / bandwidth_seconds / 1e9,
            "effective_tflops": operations / flops_seconds / 1e12,
            "bytes_moved": float(bytes_moved), "floating_point_operations": float(operations)}


def _uniform(driver: WgpuComputeDriver, values: tuple[int, int, int, int]):
    packed = np.array([values], dtype=[("a", "<u4"), ("b", "<u4"), ("c", "<u4"), ("d", "<u4")])
    return driver.create_uniform_buffer(packed)


def benchmark_driver(driver: WgpuComputeDriver, *, elements: int = 1 << 20,
                     repeats: int = 8, fma_iterations: int = 64,
                     timer=time.perf_counter) -> dict[str, Any]:
    """Compile and dispatch bandwidth/FP32 kernels on the selected real adapter."""
    validate_options(elements=elements, repeats=repeats, fma_iterations=fma_iterations)
    rng = np.random.default_rng(0xA71A5)
    left = rng.standard_normal(elements, dtype=np.float32)
    right = rng.standard_normal(elements, dtype=np.float32)
    input_buffer = driver.create_storage_buffer(left)
    right_buffer = driver.create_storage_buffer(right)
    memory_output = driver.create_empty_storage_buffer(left.nbytes)
    memory_params = _uniform(driver, (elements, 0, 0, 0))
    memory_pipeline = driver.compile_compute(MEMORY_WGSL, "memory_add")
    workgroups = ((elements + 255) // 256, 1, 1)
    driver.dispatch(memory_pipeline, [input_buffer, right_buffer, memory_output, memory_params], workgroups)
    driver.read_buffer(memory_output, np.float32, (elements,))
    start = timer()
    for _ in range(repeats):
        driver.dispatch(memory_pipeline, [input_buffer, right_buffer, memory_output, memory_params], workgroups)
    memory_out = driver.read_buffer(memory_output, np.float32, (elements,))
    bandwidth_seconds = timer() - start
    if not np.allclose(memory_out[:min(128, elements)], left[:min(128, elements)] + right[:min(128, elements)], rtol=0, atol=1e-6):
        raise RuntimeError("memory bandwidth kernel output failed CPU reference check")

    flops_output = driver.create_empty_storage_buffer(left.nbytes)
    flops_params = _uniform(driver, (elements, fma_iterations, 0, 0))
    flops_pipeline = driver.compile_compute(FLOPS_WGSL, "fma_chain")
    driver.dispatch(flops_pipeline, [input_buffer, flops_output, flops_params], workgroups)
    driver.read_buffer(flops_output, np.float32, (elements,))
    start = timer()
    for _ in range(repeats):
        driver.dispatch(flops_pipeline, [input_buffer, flops_output, flops_params], workgroups)
    flops_out = driver.read_buffer(flops_output, np.float32, (elements,))
    flops_seconds = timer() - start
    if not np.isfinite(flops_out).all() or not np.any(flops_out != left):
        raise RuntimeError("FP32 arithmetic kernel output validation failed")

    metrics = calculate_metrics(elements=elements, repeats=repeats, fma_iterations=fma_iterations,
                                bandwidth_seconds=bandwidth_seconds, flops_seconds=flops_seconds)
    return {"adapter": {"index": driver.info.index, "device": driver.info.device,
                         "vendor": driver.info.vendor, "backend": driver.info.backend_type,
                         "adapter_type": driver.info.adapter_type},
            "elements": elements, "repeats": repeats, "fma_iterations": fma_iterations,
            "bandwidth_seconds": bandwidth_seconds, "fp32_seconds": flops_seconds,
            "effective_gb_s": metrics["effective_gb_s"],
            "effective_tflops": metrics["effective_tflops"],
            "bytes_moved": int(metrics["bytes_moved"]),
            "floating_point_operations": int(metrics["floating_point_operations"]),
            "validation": "passed"}


def benchmark_adapters(*, backend: str | None = None, vendor: str | None = None,
                       elements: int = 1 << 20, repeats: int = 8,
                       fma_iterations: int = 64) -> list[dict[str, Any]]:
    """Benchmark matching enumerated devices; each adapter receives its own driver."""
    adapters = WgpuComputeDriver.list_adapters()
    selected = [a for a in adapters
                if (backend is None or a.backend_type.casefold() == backend.casefold())
                and (vendor is None or vendor.casefold() in a.vendor.casefold()
                     or vendor.casefold() in a.device.casefold())
                and a.adapter_type.upper() != "CPU"]
    if not selected:
        raise RuntimeError("no matching non-CPU wgpu adapters were enumerated")
    reports = []
    for adapter in selected:
        driver = get_wgpu_driver(adapter_index=adapter.index, prefer_backend=adapter.backend_type)
        reports.append(benchmark_driver(driver, elements=elements, repeats=repeats,
                                        fma_iterations=fma_iterations))
    return reports


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Benchmark real wgpu bandwidth and FP32 arithmetic")
    parser.add_argument("--backend", help="filter by backend, e.g. Vulkan or D3D12")
    parser.add_argument("--vendor", help="filter by vendor/device substring")
    parser.add_argument("--elements", type=int, default=1 << 20)
    parser.add_argument("--repeats", type=int, default=8)
    parser.add_argument("--fma-iterations", type=int, default=64)
    parser.add_argument("--json", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    reports = benchmark_adapters(backend=args.backend, vendor=args.vendor, elements=args.elements,
                                 repeats=args.repeats, fma_iterations=args.fma_iterations)
    if args.json:
        print(json.dumps(reports, indent=2, sort_keys=True))
    else:
        for row in reports:
            print(f"{row['adapter']['device']} / {row['adapter']['backend']}: "
                  f"{row['effective_gb_s']:.3f} GB/s, {row['effective_tflops']:.6f} TFLOP/s "
                  f"(validated, {row['elements']} elements x {row['repeats']} runs)")
    print("SILICON-158 PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
