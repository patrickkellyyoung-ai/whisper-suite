"""SILICON-184: WGSL DeltaNet / Gated-Linear-Attention shader.

One recurrent workgroup kernel implementing both Track-6C linear
attention flavours over a persistent ``[dim, dim_v]`` state matrix
(``dim, dim_v <= 64``):

* **GLA mode** (``mode=0``) — mirrors ``transformer_block``'s
  reference path: ``phi = elu+1`` feature maps,
  ``S <- decay*S + phi(k) ⊗ v``, ``out = phi(q) · S``.
* **DeltaNet mode** (``mode=1``) — delta-rule update with canonical
  L2-normalized ``phi(k)``/``phi(q)`` (keeps the feedback loop
  contractive for ``beta <= 1``): ``pred = S^T phi(k)``,
  ``err = v - pred``, ``S <- decay*S + beta * phi(k) ⊗ err``, same
  readout.

Steps loop inside a single dispatch (state phases separated by
workgroup barriers); the persistent state lives in a device buffer
the host reads/writes around each :meth:`GatedLinearAttention.run`
call, which is exactly the decode-step contract of the Python
reference. ``cpu_gla`` is the identical-semantics NumPy mirror.
Zero llama.cpp.
"""
from __future__ import annotations

import numpy as np

from atlas.silicon.wgpu_driver import WgpuComputeDriver, get_wgpu_driver

MAX_DIM = 64

DELTANET_WGSL = r"""
struct Params {
    seq: u32,
    dim: u32,
    dim_v: u32,
    mode: u32,
    decay: f32,
    beta: f32,
    _pad0: u32,
    _pad1: u32,
};

@group(0) @binding(0) var<storage, read> q_in: array<f32>;
@group(0) @binding(1) var<storage, read> k_in: array<f32>;
@group(0) @binding(2) var<storage, read> v_in: array<f32>;
@group(0) @binding(3) var<storage, read_write> out: array<f32>;
@group(0) @binding(4) var<storage, read_write> state: array<f32>;
@group(0) @binding(5) var<uniform> params: Params;

var<workgroup> pk: array<f32, 64>;
var<workgroup> pq: array<f32, 64>;
var<workgroup> err: array<f32, 64>;
var<workgroup> red: array<f32, 2>;

fn phi(x: f32) -> f32 {
    return select(exp(x), x + 1.0, x > 0.0);
}

@compute @workgroup_size(256)
fn deltanet_f32(@builtin(local_invocation_id) lid_: vec3<u32>) {
    let lid = lid_.x;
    let dim = params.dim;
    let dim_v = params.dim_v;

    for (var t: u32 = 0u; t < params.seq; t++) {
        // Feature maps for this step.
        if (lid < dim) {
            pk[lid] = phi(k_in[t * dim + lid]);
            pq[lid] = phi(q_in[t * dim + lid]);
        }
        workgroupBarrier();

        // Delta mode: L2-normalize phi(k)/phi(q) (canonical DeltaNet;
        // keeps the delta feedback loop contractive for beta <= 1).
        if (params.mode == 1u) {
            if (lid == 0u) {
                var sk: f32 = 0.0;
                var sq: f32 = 0.0;
                for (var i: u32 = 0u; i < dim; i++) {
                    sk += pk[i] * pk[i];
                    sq += pq[i] * pq[i];
                }
                red[0] = inverseSqrt(sk);
                red[1] = inverseSqrt(sq);
            }
            workgroupBarrier();
            if (lid < dim) {
                pk[lid] = pk[lid] * red[0];
                pq[lid] = pq[lid] * red[1];
            }
            workgroupBarrier();
        }

        // Delta mode: prediction error err = v - S^T phi(k).
        // GLA mode: err = v directly.
        if (lid < dim_v) {
            var e: f32 = v_in[t * dim_v + lid];
            if (params.mode == 1u) {
                var pred: f32 = 0.0;
                for (var i: u32 = 0u; i < dim; i++) {
                    pred += state[i * dim_v + lid] * pk[i];
                }
                e = e - pred;
            }
            err[lid] = e;
        }
        workgroupBarrier();

        // State update over the flattened [dim, dim_v] matrix.
        let total = dim * dim_v;
        for (var idx = lid; idx < total; idx += 256u) {
            let i = idx / dim_v;
            let j = idx % dim_v;
            let gain = select(1.0, params.beta, params.mode == 1u);
            state[idx] = params.decay * state[idx] + gain * pk[i] * err[j];
        }
        workgroupBarrier();

        // Readout: out[t, j] = sum_i phi(q)_i * S[i, j].
        if (lid < dim_v) {
            var acc: f32 = 0.0;
            for (var i: u32 = 0u; i < dim; i++) {
                acc += pq[i] * state[i * dim_v + lid];
            }
            out[t * dim_v + lid] = acc;
        }
        workgroupBarrier();
    }
}
"""


class DeltaNetError(ValueError):
    pass


def _validate(q, k, v, mode, beta, decay):
    q = np.asarray(q, dtype=np.float32)
    k = np.asarray(k, dtype=np.float32)
    v = np.asarray(v, dtype=np.float32)
    if q.ndim != 2 or k.shape != q.shape or v.ndim != 2:
        raise DeltaNetError(f"shape mismatch: q{q.shape} k{k.shape} v{v.shape}")
    if v.shape[0] != q.shape[0]:
        raise DeltaNetError("q/k/v must share the sequence length")
    dim, dim_v = q.shape[1], v.shape[1]
    if dim > MAX_DIM or dim_v > MAX_DIM:
        raise DeltaNetError(f"dim/dim_v must be <= {MAX_DIM}, got {dim}/{dim_v}")
    if mode not in (0, 1):
        raise DeltaNetError(f"mode must be 0 (GLA) or 1 (DeltaNet), got {mode}")
    if not (0.0 <= beta <= 1.0):
        raise DeltaNetError(f"beta must be in [0, 1], got {beta}")
    if not (0.0 < decay <= 1.0):
        raise DeltaNetError(f"decay must be in (0, 1], got {decay}")
    return q, k, v


def _phi(x: np.ndarray) -> np.ndarray:
    return np.where(x > 0, x + 1.0, np.exp(np.minimum(x, 80.0)))


def cpu_gla(q, k, v, *, mode: int = 0, beta: float = 1.0, decay: float = 1.0,
            state: np.ndarray | None = None, acc_dtype=np.float64):
    """NumPy mirror. Returns (out [seq, dim_v], final_state [dim, dim_v]).

    ``acc_dtype=np.float32`` mirrors GPU accumulation order for
    like-for-like parity checks (the delta feedback loop otherwise
    amplifies FP32-vs-FP64 rounding differences step over step).
    """
    q, k, v = _validate(q, k, v, mode, beta, decay)
    seq, dim = q.shape
    dim_v = v.shape[1]
    s = (np.zeros((dim, dim_v), acc_dtype) if state is None
         else np.array(state, dtype=acc_dtype, copy=True))
    if s.shape != (dim, dim_v):
        raise DeltaNetError(f"state shape {s.shape} != ({dim}, {dim_v})")
    qf, kf = _phi(q.astype(acc_dtype)), _phi(k.astype(acc_dtype))
    if mode == 1:  # DeltaNet canonical: unit-norm phi(k)/phi(q)
        kf = kf / np.maximum(np.linalg.norm(kf, axis=1, keepdims=True), 1e-12)
        qf = qf / np.maximum(np.linalg.norm(qf, axis=1, keepdims=True), 1e-12)
    out = np.zeros((seq, dim_v), dtype=acc_dtype)
    for t in range(seq):
        gain = beta if mode == 1 else 1.0
        err = v[t].astype(acc_dtype) - (s.T @ kf[t] if mode == 1 else 0.0)
        s = (decay * s + gain * np.outer(kf[t], err)).astype(acc_dtype)
        out[t] = qf[t] @ s
    return out.astype(np.float32), s.astype(np.float32)


class GatedLinearAttention:
    """Recurrent GLA/DeltaNet stepper over the WGSL kernel (persistent state)."""

    def __init__(self, driver: WgpuComputeDriver, *, mode: int = 0,
                 beta: float = 1.0, decay: float = 1.0):
        if mode not in (0, 1):
            raise DeltaNetError(f"mode must be 0 or 1, got {mode}")
        if not (0.0 <= beta <= 1.0):
            raise DeltaNetError(f"beta must be in [0, 1], got {beta}")
        if not (0.0 < decay <= 1.0):
            raise DeltaNetError(f"decay must be in (0, 1], got {decay}")
        self._drv = driver
        self._pipeline = driver.compile_compute(DELTANET_WGSL, entry_point="deltanet_f32")
        self.mode, self.beta, self.decay = mode, float(beta), float(decay)
        self._state: np.ndarray | None = None

    def reset(self) -> None:
        self._state = None

    @property
    def state(self) -> np.ndarray | None:
        return None if self._state is None else self._state.copy()

    def run(self, q, k, v) -> np.ndarray:
        q, k, v = _validate(q, k, v, self.mode, self.beta, self.decay)
        seq, dim = q.shape
        dim_v = v.shape[1]
        if self._state is None:
            self._state = np.zeros((dim, dim_v), np.float32)
        if self._state.shape != (dim, dim_v):
            raise DeltaNetError(
                f"carried state shape {self._state.shape} != ({dim}, {dim_v}); call reset()")
        params = np.zeros(1, dtype=[("seq", "<u4"), ("dim", "<u4"),
                                    ("dim_v", "<u4"), ("mode", "<u4"),
                                    ("decay", "<f4"), ("beta", "<f4"),
                                    ("p0", "<u4"), ("p1", "<u4")])
        params["seq"], params["dim"], params["dim_v"], params["mode"] = \
            seq, dim, dim_v, self.mode
        params["decay"], params["beta"] = self.decay, self.beta

        drv = self._drv
        bq = drv.create_storage_buffer(np.ascontiguousarray(q), read_only=True)
        bk = drv.create_storage_buffer(np.ascontiguousarray(k), read_only=True)
        bv = drv.create_storage_buffer(np.ascontiguousarray(v), read_only=True)
        bout = drv.create_empty_storage_buffer(max(4, q.shape[0] * dim_v * 4))
        bs = drv.create_storage_buffer(np.ascontiguousarray(self._state.copy()),
                                       read_only=False)
        bp = drv.create_uniform_buffer(params)
        drv.dispatch(self._pipeline, [bq, bk, bv, bout, bs, bp], (1, 1, 1))
        out = drv.read_buffer(bout, np.float32, (seq, dim_v))
        self._state = drv.read_buffer(bs, np.float32, (dim, dim_v))
        return out


def get_gla(driver: WgpuComputeDriver | None = None, **kwargs) -> GatedLinearAttention:
    drv = driver or get_wgpu_driver(prefer_vendor="NVIDIA", prefer_backend="Vulkan")
    return GatedLinearAttention(drv, **kwargs)


__all__ = [
    "DeltaNetError", "MAX_DIM", "DELTANET_WGSL", "cpu_gla",
    "GatedLinearAttention", "get_gla",
]
