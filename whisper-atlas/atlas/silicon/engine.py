"""SILICON-100: Pure-Silicon Unified Engine Facade (`AtlasPureSiliconEngine`).

One facade over every silicon backend, auto-routed in preference
order ``cuda -> hip -> metal -> wgpu -> cpu``:

* **cuda** - NVRTC-compiled kernels launched via the CUDA Driver API
  bridge (``atlas.silicon.nvrtc_driver.get_driver()``).
* **wgpu** - WGSL compute shaders via the cross-vendor wgpu driver
  (Vulkan/DX12/Metal through one API).
* **hip / metal** - probed honestly (toolchain/platform presence);
  unavailable on this Windows/NVIDIA host and reported as such.
* **cpu** - always available torch CPU fallback.

Operations (elementwise add, RMSNorm) execute on the selected backend
and return results on that backend's device type (torch tensors for
cuda/cpu, NumPy arrays for wgpu).  Zero llama.cpp dependency.
"""
from __future__ import annotations

import shutil
import sys
from dataclasses import dataclass
from typing import Optional

import numpy as np
import torch

__all__ = ["AtlasPureSiliconEngine", "BackendInfo", "EngineError", "PREFERENCE"]

PREFERENCE = ("cuda", "hip", "metal", "wgpu", "cpu")


class EngineError(RuntimeError):
    pass


@dataclass(frozen=True)
class BackendInfo:
    name: str
    available: bool
    detail: str = ""


ADD_CU = r"""
extern "C" __global__ void atlas_add_f32(
    const float* __restrict__ a,
    const float* __restrict__ b,
    float* __restrict__ c,
    int n
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) c[i] = a[i] + b[i];
}
"""

RMSNORM_CU = r"""
extern "C" __global__ void atlas_rmsnorm_f32(
    const float* __restrict__ x,
    const float* __restrict__ w,
    float* __restrict__ out,
    int hidden_dim,
    float eps
) {
    int row = blockIdx.x;
    int tid = threadIdx.x;
    extern __shared__ float smem[];
    const float* row_x = x + row * hidden_dim;
    float* row_out = out + row * hidden_dim;
    float sum_sq = 0.0f;
    for (int i = tid; i < hidden_dim; i += blockDim.x) {
        float v = row_x[i];
        sum_sq += v * v;
    }
    smem[tid] = sum_sq;
    __syncthreads();
    for (int stride = blockDim.x >> 1; stride > 0; stride >>= 1) {
        if (tid < stride) smem[tid] += smem[tid + stride];
        __syncthreads();
    }
    float inv_rms = rsqrtf(smem[0] / (float)hidden_dim + eps);
    for (int i = tid; i < hidden_dim; i += blockDim.x) {
        row_out[i] = row_x[i] * inv_rms * w[i];
    }
}
"""

ADD_WGSL = r"""
@group(0) @binding(0) var<storage, read> a_in: array<f32>;
@group(0) @binding(1) var<storage, read> b_in: array<f32>;
@group(0) @binding(2) var<storage, read_write> c_out: array<f32>;
@group(0) @binding(3) var<uniform> params: vec4<u32>;

@compute @workgroup_size(64)
fn add_f32(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i < params.x) { c_out[i] = a_in[i] + b_in[i]; }
}
"""

RMSNORM_WGSL = r"""
struct Params { rows: u32, cols: u32, eps: f32, _pad: u32 };
var<workgroup> shared_sum: array<f32, 64>;

@group(0) @binding(0) var<storage, read> x_in: array<f32>;
@group(0) @binding(1) var<storage, read> w_in: array<f32>;
@group(0) @binding(2) var<storage, read_write> y_out: array<f32>;
@group(0) @binding(3) var<uniform> params: Params;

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
        if (lid.x < stride) { shared_sum[lid.x] = shared_sum[lid.x] + shared_sum[lid.x + stride]; }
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


class AtlasPureSiliconEngine:
    """Auto-routing facade over cuda/hip/metal/wgpu/cpu backends."""

    def __init__(self, backend: Optional[str] = None, device_index: int = 0):
        self.device_index = device_index
        self._infos = self._probe_all()
        available = {i.name: i for i in self._infos if i.available}
        if backend is not None:
            if backend not in PREFERENCE:
                raise EngineError(
                    f"unknown backend {backend!r}; expected one of {PREFERENCE}")
            if backend not in available:
                raise EngineError(
                    f"backend {backend!r} requested but unavailable: "
                    f"{next(i.detail for i in self._infos if i.name == backend)}")
            self.backend = backend
        else:
            self.backend = next(n for n in PREFERENCE if n in available)
        self._driver = None
        self._wgpu = None
        if self.backend == "cuda":
            from atlas.silicon.nvrtc_driver import get_driver
            self._driver = get_driver()
        elif self.backend == "wgpu":
            from atlas.silicon.wgpu_driver import get_wgpu_driver
            self._wgpu = get_wgpu_driver()

    # -- probing --
    def _probe_all(self) -> list:
        infos = []
        # cuda
        cuda_detail, cuda_ok = "", False
        try:
            if torch.cuda.is_available():
                from atlas.silicon.nvrtc_driver import get_driver
                drv = get_driver()
                cuda_ok = True
                cuda_detail = (f"{drv._nvrtc_path.name}, "
                               f"{torch.cuda.device_count()} device(s)")
            else:
                cuda_detail = "torch.cuda not available"
        except Exception as exc:  # noqa: BLE001 - probe must never crash the facade
            cuda_detail = f"driver load failed: {exc}"
        infos.append(BackendInfo("cuda", cuda_ok, cuda_detail))
        # hip
        hipcc = shutil.which("hipcc")
        infos.append(BackendInfo(
            "hip", bool(hipcc),
            f"hipcc at {hipcc}" if hipcc else "no ROCm/HIP toolchain on PATH"))
        # metal
        infos.append(BackendInfo(
            "metal", sys.platform == "darwin",
            "macOS Metal" if sys.platform == "darwin" else "not a macOS host"))
        # wgpu
        try:
            from atlas.silicon.wgpu_driver import WgpuComputeDriver
            adapters = WgpuComputeDriver.list_adapters()
            infos.append(BackendInfo("wgpu", len(adapters) > 0,
                                     f"{len(adapters)} adapter(s)"))
        except Exception as exc:  # noqa: BLE001
            infos.append(BackendInfo("wgpu", False, f"wgpu probe failed: {exc}"))
        infos.append(BackendInfo("cpu", True, "always available"))
        return infos

    def backends(self) -> list:
        return list(self._infos)

    def info(self) -> dict:
        return {"selected": self.backend,
                "device_index": self.device_index,
                "backends": [{"name": i.name, "available": i.available,
                              "detail": i.detail} for i in self._infos]}

    # -- ops --
    def elementwise_add(self, a, b):
        # CUDA cannot launch a zero-block grid. Preserve the normal shape error
        # contract, then return an empty result on the selected backend without
        # touching a driver or allocating a kernel pipeline.
        if self.backend == "cuda" and not isinstance(a, torch.Tensor) and not isinstance(b, torch.Tensor):
            empty_a = np.asarray(a, dtype=np.float32)
            empty_b = np.asarray(b, dtype=np.float32)
            if empty_a.shape != empty_b.shape:
                raise EngineError(f"add shape mismatch: {empty_a.shape} vs {empty_b.shape}")
            if empty_a.size == 0:
                return torch.empty(empty_a.shape, dtype=torch.float32,
                                   device=f"cuda:{self.device_index}")
        if self.backend == "wgpu":
            empty_a = np.asarray(a, dtype=np.float32)
            empty_b = np.asarray(b, dtype=np.float32)
            if empty_a.shape != empty_b.shape:
                raise EngineError(f"add shape mismatch: {empty_a.shape} vs {empty_b.shape}")
            if empty_a.size == 0:
                return np.empty(empty_a.shape, dtype=np.float32)
        if self.backend == "cuda":
            return self._add_cuda(a, b)
        if self.backend == "wgpu":
            return self._add_wgpu(a, b)
        if self.backend == "cpu":
            ta = a if isinstance(a, torch.Tensor) else torch.tensor(a, dtype=torch.float32)
            tb = b if isinstance(b, torch.Tensor) else torch.tensor(b, dtype=torch.float32)
            return ta.cpu() + tb.cpu()
        raise EngineError(f"backend {self.backend!r} has no add implementation")

    def rmsnorm(self, x, w, eps: float = 1e-6):
        if isinstance(x, (list, tuple)):
            ndim = 2 if x and isinstance(x[0], (list, tuple)) else 1
        else:
            ndim = x.ndim
        if ndim != 2:
            raise EngineError(f"rmsnorm expects 2-D input, got ndim={ndim}")
        if self.backend == "cuda":
            return self._rmsnorm_cuda(x, w, eps)
        if self.backend == "wgpu":
            return self._rmsnorm_wgpu(x, w, eps)
        if self.backend == "cpu":
            xt = x if isinstance(x, torch.Tensor) else torch.tensor(x, dtype=torch.float32)
            wt = w if isinstance(w, torch.Tensor) else torch.tensor(w, dtype=torch.float32)
            return xt * torch.rsqrt(xt.pow(2).mean(dim=-1, keepdim=True) + eps) * wt
        raise EngineError(f"backend {self.backend!r} has no rmsnorm implementation")

    # cuda paths ------------------------------------------------------
    def _cuda_tensors(self, *vals):
        dev = f"cuda:{self.device_index}"
        out = []
        for v in vals:
            t = v if isinstance(v, torch.Tensor) else torch.tensor(v, dtype=torch.float32)
            out.append(t.to(dev))
        return out

    def _add_cuda(self, a, b):
        import ctypes
        ta, tb = self._cuda_tensors(a, b)
        flat_a, flat_b = ta.reshape(-1), tb.reshape(-1)
        if flat_a.shape != flat_b.shape:
            raise EngineError(f"add shape mismatch: {a} vs {b}")
        tc = torch.empty_like(flat_a)
        fn = self._driver.get_function(ADD_CU, "atlas_add_f32",
                                       device_idx=self.device_index)
        block = 256
        grid = -(-flat_a.numel() // block)
        self._driver.launch(
            fn, grid=(grid, 1, 1), block=(block, 1, 1),
            args=[flat_a, flat_b, tc, ctypes.c_int32(flat_a.numel())],
            stream_ptr=torch.cuda.current_stream(self.device_index).cuda_stream)
        torch.cuda.synchronize(self.device_index)
        return tc.reshape(ta.shape)

    def _rmsnorm_cuda(self, x, w, eps):
        import ctypes
        tx, tw = self._cuda_tensors(x, w)
        if tx.ndim != 2:
            raise EngineError(f"rmsnorm expects 2-D input, got shape {tuple(tx.shape)}")
        rows, cols = tx.shape
        tout = torch.empty_like(tx)
        fn = self._driver.get_function(RMSNORM_CU, "atlas_rmsnorm_f32",
                                       device_idx=self.device_index)
        block = 256
        self._driver.launch(
            fn, grid=(rows, 1, 1), block=(block, 1, 1),
            args=[tx, tw, tout, ctypes.c_int32(cols), ctypes.c_float(eps)],
            shared_mem=block * 4,
            stream_ptr=torch.cuda.current_stream(self.device_index).cuda_stream)
        torch.cuda.synchronize(self.device_index)
        return tout

    # wgpu paths ------------------------------------------------------
    def _add_wgpu(self, a, b):
        drv = self._wgpu
        na = a if isinstance(a, np.ndarray) else np.asarray(a, dtype=np.float32)
        nb = b if isinstance(b, np.ndarray) else np.asarray(b, dtype=np.float32)
        if na.shape != nb.shape:
            raise EngineError(f"add shape mismatch: {na.shape} vs {nb.shape}")
        flat_a = na.reshape(-1).astype(np.float32)
        flat_b = nb.reshape(-1).astype(np.float32)
        pipeline = drv.compile_compute(ADD_WGSL, entry_point="add_f32")
        ba = drv.create_storage_buffer(flat_a, read_only=True)
        bb = drv.create_storage_buffer(flat_b, read_only=True)
        bc = drv.create_empty_storage_buffer(flat_a.nbytes)
        params = np.zeros(1, dtype=[("n", "<u4"), ("p1", "<u4"), ("p2", "<u4"), ("p3", "<u4")])
        params["n"] = flat_a.size
        bp = drv.create_uniform_buffer(params)
        groups = -(-flat_a.size // 64)
        drv.dispatch(pipeline, [ba, bb, bc, bp], (groups, 1, 1))
        return drv.read_buffer(bc, np.float32, na.shape)

    def _rmsnorm_wgpu(self, x, w, eps):
        drv = self._wgpu
        nx = x if isinstance(x, np.ndarray) else np.asarray(x, dtype=np.float32)
        nw = w if isinstance(w, np.ndarray) else np.asarray(w, dtype=np.float32)
        if nx.ndim != 2:
            raise EngineError(f"rmsnorm expects 2-D input, got shape {nx.shape}")
        rows, cols = nx.shape
        pipeline = drv.compile_compute(RMSNORM_WGSL, entry_point="rmsnorm_f32")
        bx = drv.create_storage_buffer(nx.astype(np.float32), read_only=True)
        bw = drv.create_storage_buffer(nw.astype(np.float32), read_only=True)
        by = drv.create_empty_storage_buffer(nx.nbytes)
        params = np.zeros(1, dtype=[("rows", "<u4"), ("cols", "<u4"),
                                    ("eps", "<f4"), ("pad", "<u4")])
        params["rows"], params["cols"], params["eps"] = rows, cols, eps
        bp = drv.create_uniform_buffer(params)
        drv.dispatch(pipeline, [bx, bw, by, bp], (rows, 1, 1))
        return drv.read_buffer(by, np.float32, (rows, cols))
