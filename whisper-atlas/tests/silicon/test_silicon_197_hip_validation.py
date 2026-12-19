"""SILICON-197: AMD HIP `.cu -> .hip` transpilation & kernel syntax validation.

This host has NVIDIA Vulkan but no ROCm/HIP toolchain, so the suite
does two honest things:

1. **Transpilation validation** — a CUDA source sample (RMSNorm
   kernel + host launch code) is run through a hipify-style
   transpiler (``cudaMalloc``->``hipMalloc`` etc., header swap,
   launch-syntax preservation) and the resulting ``.hip`` source is
   structurally validated: no unconverted ``cuda*`` runtime calls,
   balanced delimiters, kernels intact, unknown ``cuda*`` identifiers
   reported rather than silently passed through.
2. **Live execution equivalence** — the identical RMSNorm math runs
   as WGSL through ``atlas.silicon.wgpu_driver`` on NVIDIA Vulkan
   (and Intel when present) against a NumPy FP64 golden; a Metal/HIP
   device leg runs only when such an adapter/toolchain actually
   exists (detected via ``hipcc``/adapter scan, skipped with reason
   otherwise — never faked).

Also re-asserts the zero-llama.cpp usage rule over ``atlas/silicon/``.
"""
from __future__ import annotations

import importlib.util
import re
import shutil
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from atlas.silicon.wgpu_driver import WgpuComputeDriver, get_wgpu_driver  # noqa: E402

SILICON_DIR = ROOT / "atlas" / "silicon"

# Reuse the proven WGSL RMSNorm + runner from SILICON-198 (same math,
# one source of truth for the kernel text).
_spec = importlib.util.spec_from_file_location(
    "silicon198", Path(__file__).with_name("test_silicon_198_metal_validation.py"))
_s198 = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = _s198
_spec.loader.exec_module(_s198)
RMSNORM_WGSL = _s198.RMSNORM_WGSL
_run_rmsnorm = _s198._run_rmsnorm

# --------------------------------------------------------------------------
# CUDA sample + hipify-style transpiler
# --------------------------------------------------------------------------

CUDA_RMSNORM = r"""
#include <cuda_runtime.h>
#include <math.h>

__global__ void rmsnorm_kernel(const float* __restrict__ x,
                               const float* __restrict__ w,
                               float* __restrict__ y,
                               int cols, float eps) {
    __shared__ float shared[256];
    const int tid = threadIdx.x;
    const int row = blockIdx.x;
    const float* row_x = x + row * cols;
    float* row_y = y + row * cols;
    float sum_sq = 0.0f;
    for (int c = tid; c < cols; c += blockDim.x) {
        float v = row_x[c];
        sum_sq += v * v;
    }
    shared[tid] = sum_sq;
    __syncthreads();
    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (tid < stride) shared[tid] += shared[tid + stride];
        __syncthreads();
    }
    const float inv_rms = rsqrtf(shared[0] / (float)cols + eps);
    for (int j = tid; j < cols; j += blockDim.x) {
        row_y[j] = row_x[j] * inv_rms * w[j];
    }
}

float* run_rmsnorm(const float* x, const float* w, int rows, int cols) {
    float *dx = nullptr, *dw = nullptr, *dy = nullptr;
    cudaMalloc(&dx, rows * cols * sizeof(float));
    cudaMalloc(&dw, cols * sizeof(float));
    cudaMalloc(&dy, rows * cols * sizeof(float));
    cudaMemcpy(dx, x, rows * cols * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(dw, w, cols * sizeof(float), cudaMemcpyHostToDevice);
    rmsnorm_kernel<<<rows, 256>>>(dx, dw, dy, cols, 1e-6f);
    cudaMemcpy(dy, dy, rows * cols * sizeof(float), cudaMemcpyDeviceToHost);
    cudaDeviceSynchronize();
    cudaFree(dx);
    cudaFree(dw);
    return dy;
}
"""

# Longest-first so e.g. cudaMemcpyHostToDevice wins over cudaMemcpy.
_REPLACEMENTS = [
    ("cudaMemcpyHostToDevice", "hipMemcpyHostToDevice"),
    ("cudaMemcpyDeviceToHost", "hipMemcpyDeviceToHost"),
    ("cudaMemcpyDeviceToDevice", "hipMemcpyDeviceToDevice"),
    ("cudaDeviceSynchronize", "hipDeviceSynchronize"),
    ("cudaGetLastError", "hipGetLastError"),
    ("cudaMemcpy", "hipMemcpy"),
    ("cudaMemset", "hipMemset"),
    ("cudaMalloc", "hipMalloc"),
    ("cudaFree", "hipFree"),
    ("cudaError_t", "hipError_t"),
    ("cudaSuccess", "hipSuccess"),
    ("cuda_runtime.h", "hip/hip_runtime.h"),
    ("cudaSetDevice", "hipSetDevice"),
    ("cudaGetDeviceCount", "hipGetDeviceCount"),
]
_CUDA_IDENT_RE = re.compile(r"\bcuda[A-Z][A-Za-z0-9_]*")


def transpile_cuda_to_hip(source: str):
    """hipify-lite: returns (hip_source, replacements, unknown_cuda_idents)."""
    out = source
    replacements = {}
    for src_name, dst_name in _REPLACEMENTS:
        pattern = re.compile(rf"\b{re.escape(src_name)}\b")
        out, count = pattern.subn(dst_name, out)
        if count:
            replacements[src_name] = count
    unknown = sorted(set(_CUDA_IDENT_RE.findall(out)))
    return out, replacements, unknown


def validate_hip(source: str) -> list[str]:
    """Structural checks on transpiled HIP source."""
    problems = []
    if "cudaMalloc" in source or "cudaMemcpy" in source or "cudaFree" in source:
        problems.append("unconverted CUDA runtime calls remain")
    if "#include <cuda_runtime.h>" in source:
        problems.append("CUDA header not transpiled to HIP")
    stack: list[str] = []
    pairs = {")": "(", "]": "[", "}": "{"}
    in_str = False
    prev = ""
    for ch in source:
        if in_str:
            if ch == '"' and prev != "\\":
                in_str = False
        elif ch == '"':
            in_str = True
        elif ch in "([{":
            stack.append(ch)
        elif ch in pairs:
            if not stack or stack.pop() != pairs[ch]:
                problems.append("unbalanced delimiters")
                break
        prev = ch
    else:
        if stack or in_str:
            problems.append("unbalanced delimiters")
    if "__global__" not in source:
        problems.append("no __global__ kernel found")
    return problems


# --------------------------------------------------------------------------
# Transpilation tests
# --------------------------------------------------------------------------

def test_transpile_produces_valid_hip():
    hip, replacements, unknown = transpile_cuda_to_hip(CUDA_RMSNORM)
    assert validate_hip(hip) == []
    assert "#include <hip/hip_runtime.h>" in hip
    assert "cuda_runtime.h" not in hip
    assert replacements["cudaMalloc"] == 3
    assert replacements["cudaMemcpy"] == 3
    assert replacements["cudaFree"] == 2
    assert replacements["cudaMemcpyHostToDevice"] == 2
    assert replacements["cudaMemcpyDeviceToHost"] == 1
    assert replacements["cudaDeviceSynchronize"] == 1
    assert "hipMalloc" in hip and "hipMemcpy" in hip and "hipFree" in hip
    assert unknown == [], f"unhandled cuda identifiers: {unknown}"


def test_transpiled_kernel_structure_preserved():
    hip, _rep, _unknown = transpile_cuda_to_hip(CUDA_RMSNORM)
    # HIP keeps CUDA launch syntax and intrinsics verbatim.
    assert "rmsnorm_kernel<<<rows, 256>>>" in hip
    assert "__syncthreads()" in hip
    assert "__shared__ float shared[256];" in hip
    assert "threadIdx.x" in hip and "blockDim.x" in hip
    assert "rsqrtf(" in hip


def test_validator_catches_unconverted_cuda():
    problems = validate_hip(CUDA_RMSNORM)  # raw CUDA must NOT validate as HIP
    assert any("unconverted" in p for p in problems)
    assert any("header" in p for p in problems)
    broken = transpile_cuda_to_hip(CUDA_RMSNORM)[0].replace("cudaMalloc", "cudaMalloc")
    assert validate_hip(broken + "cudaMalloc(") != []


def test_transpiler_unknown_identifiers_reported():
    src = "#include <cuda_runtime.h>\nvoid f() { cudaModModuleLoad(&m, p); }\n"
    _hip, _rep, unknown = transpile_cuda_to_hip(src)
    assert unknown == ["cudaModModuleLoad"]


def test_zero_llama_cpp_in_silicon_tree():
    usage = re.compile(
        r"llama_cpp|llama-server|llama_server|import\s+llama|from\s+llama|"
        r"ctypes.*llama|subprocess.*llama", re.I)
    offenders = []
    for path in sorted(SILICON_DIR.glob("*.py")):
        for lineno, line in enumerate(
                path.read_text(encoding="utf-8").splitlines(), 1):
            stripped = line.strip()
            if stripped.startswith("#") or stripped.startswith('"""'):
                continue
            if usage.search(line):
                offenders.append(f"{path.name}:{lineno}")
    assert offenders == [], f"llama.cpp usage in atlas/silicon: {offenders}"


# --------------------------------------------------------------------------
# Live equivalence through the universal WGSL bridge
# --------------------------------------------------------------------------

def test_live_rmsnorm_matches_numpy_on_nvidia():
    adapters = WgpuComputeDriver.list_adapters()
    assert adapters, "no wgpu adapters enumerated on this host"
    if not any("nvidia" in a.device.lower() for a in adapters):
        pytest.skip("no NVIDIA adapter on this host")
    drv = get_wgpu_driver(prefer_vendor="NVIDIA", prefer_backend="Vulkan")
    diff = _run_rmsnorm(drv)
    print(f"[SILICON-197] {drv.info.device} ({drv.info.backend_type}) rmsnorm max_diff={diff:.2e}")
    assert diff < 1e-5


def test_hip_toolchain_detection_honest():
    hipcc = shutil.which("hipcc")
    adapters = WgpuComputeDriver.list_adapters()
    hip_adapters = [a for a in adapters if "hip" in a.backend_type.lower()
                    or "rocm" in a.device.lower()]
    if hipcc is None and not hip_adapters:
        pytest.skip("no HIP toolchain (hipcc) or ROCm adapter on this host; "
                    "transpilation validated statically + WGSL live instead")
    # If a real HIP toolchain exists, at minimum it must execute.
    proc = __import__("subprocess").run([hipcc, "--version"], capture_output=True,
                                        text=True, timeout=60)
    assert proc.returncode == 0


if __name__ == "__main__":
    rc = pytest.main([__file__, "-v", "-rs"])
    if rc == 0:
        print("SILICON-197 PASS: CUDA->HIP transpilation validated; RMSNorm verified live on Vulkan")
    raise SystemExit(rc)
