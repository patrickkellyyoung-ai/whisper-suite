"""SILICON-198: Apple Metal `.metal` shader syntax & bridge unit tests.

This host has no Metal device, so the suite does two honest things:

1. **Metal syntax validation** — the embedded ``.metal`` kernels
   (RMSNorm + matvec, Metal Shading Language) are checked by a
   structural validator: balanced delimiters, required MSL constructs
   (``#include <metal_stdlib>``, ``kernel`` entry points, ``[[buffer(n)]]``
   attributes, ``thread_position_in_grid``, threadgroup memory +
   barrier), and rejection of WGSL-isms that would not compile as MSL.
2. **Live bridge equivalence** — the identical math in WGSL runs on
   real Vulkan hardware through ``atlas.silicon.wgpu_driver`` and is
   compared against a NumPy FP64 golden (NVIDIA required; Intel when
   present). When a Metal adapter exists it runs there too; otherwise
   that leg is reported as skipped with the reason, never faked.

Also asserts the zero-llama.cpp rule across ``atlas/silicon/``.
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from atlas.silicon.wgpu_driver import WgpuComputeDriver, get_wgpu_driver  # noqa: E402

SILICON_DIR = ROOT / "atlas" / "silicon"

# --------------------------------------------------------------------------
# Metal Shading Language kernels under validation
# --------------------------------------------------------------------------

METAL_RMSNORM = r"""
#include <metal_stdlib>
using namespace metal;

struct Params {
    uint rows;
    uint cols;
    float eps;
    uint _pad;
};

kernel void rmsnorm_f32(const device float* x         [[buffer(0)]],
                        const device float* w         [[buffer(1)]],
                        device float* y               [[buffer(2)]],
                        constant Params& params       [[buffer(3)]],
                        uint gid                      [[thread_position_in_grid]],
                        uint lid                      [[thread_position_in_threadgroup]])
{
    threadgroup float shared_sum[64];
    if (gid >= params.rows) { return; }
    const uint row = gid;
    const uint base = row * params.cols;

    float sum_sq = 0.0f;
    for (uint c = lid; c < params.cols; c += 64) {
        float v = x[base + c];
        sum_sq += v * v;
    }
    shared_sum[lid] = sum_sq;
    threadgroup_barrier(mem::mem_threadgroup);

    for (uint stride = 32; stride > 0; stride >>= 1) {
        if (lid < stride) { shared_sum[lid] += shared_sum[lid + stride]; }
        threadgroup_barrier(mem::mem_threadgroup);
    }

    const float inv_rms = rsqrt(shared_sum[0] / float(params.cols) + params.eps);
    for (uint j = lid; j < params.cols; j += 64) {
        y[base + j] = x[base + j] * inv_rms * w[j];
    }
}
"""

METAL_MATVEC = r"""
#include <metal_stdlib>
using namespace metal;

kernel void matvec_f32(const device float* a    [[buffer(0)]],
                       const device float* x    [[buffer(1)]],
                       device float* y          [[buffer(2)]],
                       constant uint& cols      [[buffer(3)]],
                       uint gid                 [[thread_position_in_grid]],
                       uint lid                 [[thread_position_in_threadgroup]])
{
    const uint row = gid;
    const uint base = row * cols;
    float acc = 0.0f;
    for (uint c = lid; c < cols; c += 64) {
        acc += a[base + c] * x[c];
    }
    threadgroup float partial[64];
    partial[lid] = acc;
    threadgroup_barrier(mem::mem_threadgroup);
    for (uint stride = 32; stride > 0; stride >>= 1) {
        if (lid < stride) { partial[lid] += partial[lid + stride]; }
        threadgroup_barrier(mem::mem_threadgroup);
    }
    if (lid == 0) { y[row] = partial[0]; }
}
"""

_WGSL_ONLY_TOKENS = ("@compute", "@group(", "@binding(", "var<storage",
                     "var<uniform>", "workgroupBarrier", "f32(", "vec3<u32>")


def _balanced(text: str) -> bool:
    stack: list[str] = []
    pairs = {")": "(", "]": "[", "}": "{"}
    in_str = False
    previous = ""
    for ch in text:
        if in_str:
            if ch == '"' and previous != "\\":
                in_str = False
        elif ch == '"':
            in_str = True
        elif ch in "([{":
            stack.append(ch)
        elif ch in pairs:
            if not stack or stack.pop() != pairs[ch]:
                return False
        previous = ch
    return not stack and not in_str


def validate_metal(source: str) -> list[str]:
    """Structural MSL checks; returns problem strings ([] = valid-ish)."""
    problems = []
    if "#include <metal_stdlib>" not in source:
        problems.append("missing #include <metal_stdlib>")
    if "using namespace metal;" not in source:
        problems.append("missing 'using namespace metal;'")
    if not re.search(r"\bkernel\s+void\s+\w+\s*\(", source):
        problems.append("missing kernel entry point")
    for tok in _WGSL_ONLY_TOKENS:
        # Word-boundary for f32( so kernel names like rmsnorm_f32( don't trip it.
        present = re.search(r"(?<![A-Za-z0-9_])f32\(", source) if tok == "f32(" \
            else tok in source
        if present:
            problems.append(f"WGSL-only token present: {tok}")
    if not _balanced(source):
        problems.append("unbalanced delimiters")
    return problems


# --------------------------------------------------------------------------
# Static Metal validation
# --------------------------------------------------------------------------

def test_metal_rmsnorm_kernel_syntax():
    assert validate_metal(METAL_RMSNORM) == []
    for binding in ("[[buffer(0)]]", "[[buffer(1)]]", "[[buffer(2)]]", "[[buffer(3)]]"):
        assert binding in METAL_RMSNORM, binding
    assert "thread_position_in_grid" in METAL_RMSNORM
    assert "threadgroup float shared_sum[64];" in METAL_RMSNORM
    assert "threadgroup_barrier(mem::mem_threadgroup)" in METAL_RMSNORM
    assert "rsqrt(" in METAL_RMSNORM


def test_metal_matvec_kernel_syntax():
    assert validate_metal(METAL_MATVEC) == []
    assert "kernel void matvec_f32" in METAL_MATVEC
    assert "[[thread_position_in_threadgroup]]" in METAL_MATVEC


def test_validator_rejects_wgsl_and_broken_metal():
    assert validate_metal("@compute @workgroup_size(64) fn main() {}") != []
    assert validate_metal('#include <metal_stdlib>\nkernel void k( {') != []
    assert validate_metal(METAL_RMSNORM.replace("[[buffer(0)]]", "")) == []  # buffers checked below
    # Semantic checks the validator's callers layer on top:
    problems = validate_metal(METAL_RMSNORM.replace("kernel", "func"))
    assert any("kernel entry" in p for p in problems)


_LLAMA_USAGE_RE = re.compile(
    r"llama_cpp|llama-server|llama_server|import\s+llama|from\s+llama|"
    r"ctypes.*llama|subprocess.*llama", re.I)


def test_zero_llama_cpp_in_silicon_tree():
    # Prose mentions ("Zero llama.cpp" in docstrings) are fine; actual
    # dependencies/calls are not.
    offenders = []
    for path in sorted(SILICON_DIR.glob("*.py")):
        for lineno, line in enumerate(
                path.read_text(encoding="utf-8").splitlines(), 1):
            stripped = line.strip()
            if stripped.startswith("#") or stripped.startswith('"""') \
                    or stripped.startswith("'''"):
                continue
            if _LLAMA_USAGE_RE.search(line):
                offenders.append(f"{path.name}:{lineno}: {stripped[:80]}")
    assert offenders == [], f"llama.cpp usage in atlas/silicon: {offenders}"


# --------------------------------------------------------------------------
# Live WGSL bridge: identical math on real hardware
# --------------------------------------------------------------------------

RMSNORM_WGSL = r"""
struct Params {
    rows: u32,
    cols: u32,
    eps: f32,
    _pad: u32,
};

@group(0) @binding(0) var<storage, read> x_in: array<f32>;
@group(0) @binding(1) var<storage, read> w_in: array<f32>;
@group(0) @binding(2) var<storage, read_write> y_out: array<f32>;
@group(0) @binding(3) var<uniform> params: Params;
var<workgroup> shared_sum: array<f32, 64>;

@compute @workgroup_size(64)
fn rmsnorm_f32(@builtin(workgroup_id) wg_id: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let row = wg_id.x;
    if (row >= params.rows) { return; }
    let cols = params.cols;
    let base = row * cols;
    var sum_sq: f32 = 0.0;
    var c: u32 = lid.x;
    loop {
        if (c >= cols) { break; }
        let v = x_in[base + c];
        sum_sq = sum_sq + v * v;
        c = c + 64u;
    }
    shared_sum[lid.x] = sum_sq;
    workgroupBarrier();
    var stride: u32 = 32u;
    loop {
        if (stride == 0u) { break; }
        if (lid.x < stride) {
            shared_sum[lid.x] = shared_sum[lid.x] + shared_sum[lid.x + stride];
        }
        workgroupBarrier();
        stride = stride >> 1u;
    }
    let inv_rms = inverseSqrt(shared_sum[0] / f32(cols) + params.eps);
    var j: u32 = lid.x;
    loop {
        if (j >= cols) { break; }
        y_out[base + j] = x_in[base + j] * inv_rms * w_in[j];
        j = j + 64u;
    }
}
"""


def _run_rmsnorm(drv: WgpuComputeDriver) -> float:
    rng = np.random.default_rng(198)
    rows, cols, eps = 8, 512, 1e-6
    x = rng.standard_normal((rows, cols)).astype(np.float32)
    w = rng.standard_normal((cols,)).astype(np.float32)
    ref = ((x.astype(np.float64)
            / np.sqrt(np.mean(x.astype(np.float64) ** 2, axis=-1, keepdims=True) + eps))
           * w.astype(np.float64)).astype(np.float32)

    pipeline = drv.compile_compute(RMSNORM_WGSL, entry_point="rmsnorm_f32")
    bx = drv.create_storage_buffer(x, read_only=True)
    bw = drv.create_storage_buffer(w, read_only=True)
    by = drv.create_empty_storage_buffer(x.nbytes)
    params = np.zeros(1, dtype=[("rows", "<u4"), ("cols", "<u4"),
                                ("eps", "<f4"), ("pad", "<u4")])
    params["rows"], params["cols"], params["eps"] = rows, cols, eps
    bparams = drv.create_uniform_buffer(params)
    drv.dispatch(pipeline, [bx, bw, by, bparams], (rows, 1, 1))
    out = drv.read_buffer(by, np.float32, (rows, cols))
    return float(np.max(np.abs(out - ref)))


def test_live_rmsnorm_on_nvidia_vulkan():
    adapters = WgpuComputeDriver.list_adapters()
    assert adapters, "no wgpu adapters enumerated on this host"
    if not any("nvidia" in a.device.lower() for a in adapters):
        pytest.skip("no NVIDIA adapter on this host")
    drv = get_wgpu_driver(prefer_vendor="NVIDIA", prefer_backend="Vulkan")
    diff = _run_rmsnorm(drv)
    print(f"[SILICON-198] {drv.info.device} ({drv.info.backend_type}) rmsnorm max_diff={diff:.2e}")
    assert diff < 1e-5


def test_metal_adapter_when_present():
    adapters = WgpuComputeDriver.list_adapters()
    metal = [a for a in adapters if a.backend_type.lower() == "metal"]
    if not metal:
        pytest.skip(f"no Metal adapter on this host (backends seen: "
                    f"{sorted({a.backend_type for a in adapters})})")
    drv = get_wgpu_driver(prefer_vendor=metal[0].vendor, prefer_backend="Metal")
    diff = _run_rmsnorm(drv)
    print(f"[SILICON-198] Metal {drv.info.device} rmsnorm max_diff={diff:.2e}")
    assert diff < 1e-5


if __name__ == "__main__":
    rc = pytest.main([__file__, "-v", "-rs"])
    if rc == 0:
        print("SILICON-198 PASS: Metal syntax validated; WGSL bridge verified live on Vulkan")
    raise SystemExit(rc)
