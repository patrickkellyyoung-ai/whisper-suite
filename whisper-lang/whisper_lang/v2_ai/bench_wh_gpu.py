"""Benchmark parsed Whisper `.wh` WGSL matmul against NumPy on real hardware."""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Sequence

import numpy as np
import wgpu

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from whisper_lang.v2_ai.wgsl_codegen import compile_shader, extract_shader

PASS_TOKEN = "WHISP2_034_GPU_MATMUL_PASS"


def _wh_source(n: int) -> str:
    return f'''shader wgsl {{
@group(0) @binding(0) var<storage, read> a: array<f32>;
@group(0) @binding(1) var<storage, read> b: array<f32>;
@group(0) @binding(2) var<storage, read_write> c: array<f32>;
const N: u32 = {n}u;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {{
  let index = gid.x;
  if (index >= N * N) {{ return; }}
  let row = index / N;
  let col = index % N;
  var sum: f32 = 0.0;
  for (var k: u32 = 0u; k < N; k = k + 1u) {{
    sum = sum + a[row * N + k] * b[k * N + col];
  }}
  c[index] = sum;
}}
}}'''


def _numpy_matmul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    if a.ndim != 2 or b.ndim != 2 or a.shape[1] != b.shape[0]:
        raise ValueError("matmul operands must be rank-2 with matching contraction dimensions")
    return np.matmul(a, b)


def _select_adapter():
    adapters = list(wgpu.gpu.enumerate_adapters_sync())
    physical = [a for a in adapters if a.info.get("adapter_type") in {"DiscreteGPU", "IntegratedGPU"}]
    vulkan = [a for a in physical if str(a.info.get("backend_type", "")).casefold() == "vulkan"]
    candidates = vulkan or physical
    if not candidates:
        raise RuntimeError("no physical WebGPU adapter available for matmul benchmark")
    adapter = candidates[0]
    return adapter, adapter.request_device_sync()


def _gpu_matmul(a: np.ndarray, b: np.ndarray, device) -> np.ndarray:
    n = int(a.shape[0])
    dispatch = compile_shader(device, extract_shader(_wh_source(n)))
    left = np.ascontiguousarray(a, dtype=np.float32)
    right = np.ascontiguousarray(b, dtype=np.float32)
    output = device.create_buffer(size=left.nbytes,
        usage=wgpu.BufferUsage.STORAGE | wgpu.BufferUsage.COPY_SRC | wgpu.BufferUsage.COPY_DST)
    a_buf = device.create_buffer_with_data(data=left, usage=wgpu.BufferUsage.STORAGE)
    b_buf = device.create_buffer_with_data(data=right, usage=wgpu.BufferUsage.STORAGE)
    dispatch.dispatch(((n * n + 63) // 64, 1, 1), bindings={0: [
        {"binding": 0, "resource": {"buffer": a_buf}},
        {"binding": 1, "resource": {"buffer": b_buf}},
        {"binding": 2, "resource": {"buffer": output}},
    ]})
    return np.frombuffer(device.queue.read_buffer(output), dtype=np.float32).reshape(n, n).copy()


def run_benchmark(size: int = 32, repeats: int = 3, seed: int = 1729) -> dict[str, object]:
    if not 1 <= size <= 256:
        raise ValueError("size must be in [1, 256]")
    if repeats < 1:
        raise ValueError("repeats must be positive")
    rng = np.random.default_rng(seed)
    a = rng.standard_normal((size, size), dtype=np.float32)
    b = rng.standard_normal((size, size), dtype=np.float32)
    # Parse and validate shader before timing to separate compile cost from steady-state dispatch.
    block = extract_shader(_wh_source(size))
    adapter, device = _select_adapter()
    dispatch = compile_shader(device, block)
    left = np.ascontiguousarray(a)
    right = np.ascontiguousarray(b)
    a_buf = device.create_buffer_with_data(data=left, usage=wgpu.BufferUsage.STORAGE)
    b_buf = device.create_buffer_with_data(data=right, usage=wgpu.BufferUsage.STORAGE)
    out_buf = device.create_buffer(size=left.nbytes,
        usage=wgpu.BufferUsage.STORAGE | wgpu.BufferUsage.COPY_SRC | wgpu.BufferUsage.COPY_DST)
    bindings = {0: [{"binding": 0, "resource": {"buffer": a_buf}},
                    {"binding": 1, "resource": {"buffer": b_buf}},
                    {"binding": 2, "resource": {"buffer": out_buf}}]}
    workgroups = ((size * size + 63) // 64, 1, 1)
    expected = _numpy_matmul(a, b)
    # Warm-up verifies dispatch path before collecting timings.
    dispatch.dispatch(workgroups, bindings=bindings)
    actual = np.frombuffer(device.queue.read_buffer(out_buf), dtype=np.float32).reshape(size, size).copy()
    if not np.allclose(actual, expected, rtol=2e-4, atol=2e-4):
        raise AssertionError(f"WGSL matmul mismatch; max error {float(np.max(np.abs(actual - expected)))}")
    gpu_times, numpy_times = [], []
    for _ in range(repeats):
        start = time.perf_counter()
        dispatch.dispatch(workgroups, bindings=bindings)
        device.queue.read_buffer(out_buf)
        gpu_times.append(time.perf_counter() - start)
        start = time.perf_counter()
        _numpy_matmul(a, b)
        numpy_times.append(time.perf_counter() - start)
    gpu_median, numpy_median = float(np.median(gpu_times)), float(np.median(numpy_times))
    return {"size": size, "repeats": repeats, "adapter": str(adapter.info.get("device", "unknown")),
            "backend": str(adapter.info.get("backend_type", "unknown")),
            "max_abs_error": float(np.max(np.abs(actual - expected))),
            "gpu_dispatch_ms": gpu_median * 1000,
            "numpy_matmul_ms": numpy_median * 1000,
            "gpu_over_numpy_speedup": numpy_median / max(gpu_median, 1e-12),
            "correct": True}


def _self_test() -> None:
    a = np.array([[1, 2], [3, 4]], dtype=np.float32)
    b = np.array([[5, 6], [7, 8]], dtype=np.float32)
    assert np.array_equal(_numpy_matmul(a, b), np.array([[19, 22], [43, 50]], dtype=np.float32))
    try:
        _numpy_matmul(np.ones((2, 3)), np.ones((2, 2)))
    except ValueError:
        pass
    else:
        raise AssertionError("invalid matrix shapes were accepted")
    for args in ((0, 1), (2, 0), (257, 1)):
        try:
            run_benchmark(args[0], args[1])
        except ValueError:
            pass
        else:
            raise AssertionError(f"invalid benchmark arguments accepted: {args}")
    print(PASS_TOKEN)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--size", type=int, default=32)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--token", default=PASS_TOKEN)
    args = parser.parse_args(argv)
    if args.self_test:
        _self_test()
    else:
        result = run_benchmark(args.size, args.repeats)
        print("WH_GPU_MATMUL_RESULT", json.dumps(result, sort_keys=True))
        print(args.token)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
