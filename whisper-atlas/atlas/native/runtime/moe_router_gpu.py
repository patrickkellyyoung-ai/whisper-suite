"""GPU MoE top-K router with softmax or sigmoid scoring, and a load-balance scorer.

For T tokens and E experts with router logits L[T, E]:

  scores  P[t, e] = softmax_e(L[t, :])            (mode "softmax")
                  = sigmoid(L[t, e])              (mode "sigmoid")
  top-K   idx[t, :]  = the K experts with the highest score (ties: lower index first)
  weights w[t, j]    = P[t, idx[t, j]] / sum_j P[t, idx[t, j]]   (renormalised over the K)

Load-balance auxiliary loss (Switch-Transformer style), computed over the batch:

  f[e] = (number of (token, slot) pairs routed to e) / (T * K)
  p[e] = mean over tokens of P[t, e]
  aux  = E * sum_e f[e] * p[e]        (1.0 when routing is perfectly balanced)

Two WGSL kernels: route (one workgroup per token, one thread per expert, tree reductions
for the softmax and for each top-K argmax) and balance (one workgroup reducing over the
tokens). The launcher runs them on a real WebGPU adapter.

Deliverable: whisper_atlas/atlas/native/runtime/moe_router_gpu.py
"""
from __future__ import annotations

import struct
import sys

import numpy as np

MAX_EXPERTS = 64
MODE_SOFTMAX = 0
MODE_SIGMOID = 1

ROUTE_WGSL = """
struct Params {
    tokens: u32,
    experts: u32,
    k: u32,
    mode: u32,
};

@group(0) @binding(0) var<storage, read> logits: array<f32>;
@group(0) @binding(1) var<storage, read_write> probs: array<f32>;
@group(0) @binding(2) var<storage, read_write> idx: array<u32>;
@group(0) @binding(3) var<storage, read_write> weights: array<f32>;
@group(0) @binding(4) var<uniform> params: Params;

var<workgroup> red: array<f32, 64>;
var<workgroup> sel_val: array<f32, 64>;
var<workgroup> sel_idx: array<u32, 64>;
var<workgroup> taken: array<u32, 64>;

fn reduce_max(tid: u32) {
    var stride: u32 = 32u;
    loop {
        if (stride == 0u) { break; }
        if (tid < stride) {
            red[tid] = max(red[tid], red[tid + stride]);
        }
        workgroupBarrier();
        stride = stride / 2u;
    }
}

fn reduce_sum(tid: u32) {
    var stride: u32 = 32u;
    loop {
        if (stride == 0u) { break; }
        if (tid < stride) {
            red[tid] = red[tid] + red[tid + stride];
        }
        workgroupBarrier();
        stride = stride / 2u;
    }
}

@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let t = wg.x;
    let tid = lid.x;
    let e_count = params.experts;
    let valid = tid < e_count;
    let x = select(-1.0e30, logits[t * e_count + tid], valid);

    var p: f32 = 0.0;
    if (params.mode == 0u) {
        red[tid] = select(-1.0e30, x, valid);
        workgroupBarrier();
        reduce_max(tid);
        let m = red[0];
        workgroupBarrier();
        let ex = select(0.0, exp(x - m), valid);
        red[tid] = ex;
        workgroupBarrier();
        reduce_sum(tid);
        let total = red[0];
        workgroupBarrier();
        p = select(0.0, ex / total, valid);
    } else {
        p = select(0.0, 1.0 / (1.0 + exp(-x)), valid);
    }
    if (valid) {
        probs[t * e_count + tid] = p;
    }

    taken[tid] = 0u;
    workgroupBarrier();
    for (var j: u32 = 0u; j < params.k; j = j + 1u) {
        let cand = valid && taken[tid] == 0u;
        sel_val[tid] = select(-1.0, p, cand);
        sel_idx[tid] = tid;
        workgroupBarrier();
        var stride: u32 = 32u;
        loop {
            if (stride == 0u) { break; }
            if (tid < stride) {
                let a = sel_val[tid];
                let b = sel_val[tid + stride];
                if (b > a || (b == a && sel_idx[tid + stride] < sel_idx[tid])) {
                    sel_val[tid] = b;
                    sel_idx[tid] = sel_idx[tid + stride];
                }
            }
            workgroupBarrier();
            stride = stride / 2u;
        }
        let best = sel_idx[0];
        if (tid == 0u) {
            idx[t * params.k + j] = best;
            taken[best] = 1u;
        }
        workgroupBarrier();
    }

    if (tid == 0u) {
        var total: f32 = 0.0;
        for (var j: u32 = 0u; j < params.k; j = j + 1u) {
            total = total + probs[t * e_count + idx[t * params.k + j]];
        }
        for (var j: u32 = 0u; j < params.k; j = j + 1u) {
            let ej = idx[t * params.k + j];
            weights[t * params.k + j] = probs[t * e_count + ej] / total;
        }
    }
}
"""

BALANCE_WGSL = """
struct Params {
    tokens: u32,
    experts: u32,
    k: u32,
    pad: u32,
};

@group(0) @binding(0) var<storage, read> probs: array<f32>;
@group(0) @binding(1) var<storage, read> idx: array<u32>;
@group(0) @binding(2) var<storage, read_write> aux: array<f32>;
@group(0) @binding(3) var<uniform> params: Params;

var<workgroup> red: array<f32, 64>;

@compute @workgroup_size(64)
fn main(@builtin(local_invocation_id) lid: vec3<u32>) {
    let tid = lid.x;
    let e = tid;
    let valid = e < params.experts;
    var count: f32 = 0.0;
    var psum: f32 = 0.0;
    if (valid) {
        for (var t: u32 = 0u; t < params.tokens; t = t + 1u) {
            psum = psum + probs[t * params.experts + e];
            for (var j: u32 = 0u; j < params.k; j = j + 1u) {
                if (idx[t * params.k + j] == e) {
                    count = count + 1.0;
                }
            }
        }
    }
    let f = count / (f32(params.tokens) * f32(params.k));
    let pm = psum / f32(params.tokens);
    red[tid] = select(0.0, f * pm, valid);
    workgroupBarrier();
    var stride: u32 = 32u;
    loop {
        if (stride == 0u) { break; }
        if (tid < stride) {
            red[tid] = red[tid] + red[tid + stride];
        }
        workgroupBarrier();
        stride = stride / 2u;
    }
    if (tid == 0u) {
        aux[0] = f32(params.experts) * red[0];
    }
}
"""


def router_reference(logits: np.ndarray, k: int, mode: int = MODE_SOFTMAX):
    """CPU reference. Returns (probs [T,E], idx [T,K] int64, weights [T,K], aux float)."""
    logits = np.asarray(logits, dtype=np.float32)
    t_count, e_count = logits.shape
    if mode == MODE_SOFTMAX:
        z = logits - logits.max(axis=1, keepdims=True)
        probs = np.exp(z)
        probs = probs / probs.sum(axis=1, keepdims=True)
    else:
        probs = 1.0 / (1.0 + np.exp(-logits))
    probs = probs.astype(np.float32)
    order = np.argsort(-probs, axis=1, kind="stable")[:, :k]
    weights = np.take_along_axis(probs, order, axis=1)
    weights = (weights / weights.sum(axis=1, keepdims=True)).astype(np.float32)
    counts = np.zeros(e_count, dtype=np.float64)
    for t in range(t_count):
        for e in order[t]:
            counts[e] += 1
    f = counts / (t_count * k)
    p = probs.mean(axis=0)
    aux = float(e_count * np.sum(f * p))
    return probs, order.astype(np.int64), weights, aux


class MoeRouterGpu:
    """Runs the two WGSL kernels on a WebGPU adapter."""

    def __init__(self, power_preference: str = "high-performance"):
        import wgpu

        self._wgpu = wgpu
        adapter = wgpu.gpu.request_adapter_sync(power_preference=power_preference)
        if adapter is None:
            raise RuntimeError("no WebGPU adapter available")
        self.adapter_info = dict(adapter.info)
        self.device = adapter.request_device_sync()
        self._route = self.device.create_compute_pipeline(
            layout="auto",
            compute={"module": self.device.create_shader_module(code=ROUTE_WGSL), "entry_point": "main"},
        )
        self._balance = self.device.create_compute_pipeline(
            layout="auto",
            compute={"module": self.device.create_shader_module(code=BALANCE_WGSL), "entry_point": "main"},
        )

    def _buf(self, size: int, data: bytes | None = None):
        wgpu = self._wgpu
        usage = wgpu.BufferUsage.STORAGE | wgpu.BufferUsage.COPY_SRC
        if data is None:
            return self.device.create_buffer(size=size, usage=usage)
        return self.device.create_buffer_with_data(data=data, usage=usage)

    def _uniform(self, *vals):
        return self.device.create_buffer_with_data(
            data=struct.pack("<4I", *vals), usage=self._wgpu.BufferUsage.UNIFORM
        )

    def _bind(self, pipe, entries):
        return self.device.create_bind_group(
            layout=pipe.get_bind_group_layout(0),
            entries=[
                {"binding": i, "resource": {"buffer": b, "offset": 0, "size": b.size}}
                for i, b in enumerate(entries)
            ],
        )

    def route(self, logits: np.ndarray, k: int, mode: int = MODE_SOFTMAX):
        logits = np.ascontiguousarray(logits, dtype=np.float32)
        if logits.ndim != 2:
            raise ValueError("logits must be [tokens, experts]")
        t_count, e_count = logits.shape
        if not 0 < e_count <= MAX_EXPERTS:
            raise ValueError(f"experts must be in 1..{MAX_EXPERTS}")
        if not 0 < k <= e_count:
            raise ValueError("k must be in 1..experts")
        if t_count <= 0:
            raise ValueError("tokens must be positive")
        if mode not in (MODE_SOFTMAX, MODE_SIGMOID):
            raise ValueError("mode must be softmax or sigmoid")

        l_buf = self._buf(logits.nbytes, logits.tobytes())
        p_buf = self._buf(t_count * e_count * 4)
        i_buf = self._buf(t_count * k * 4)
        w_buf = self._buf(t_count * k * 4)
        u_buf = self._uniform(t_count, e_count, k, mode)
        bind = self._bind(self._route, [l_buf, p_buf, i_buf, w_buf, u_buf])
        enc = self.device.create_command_encoder()
        cp = enc.begin_compute_pass()
        cp.set_pipeline(self._route)
        cp.set_bind_group(0, bind)
        cp.dispatch_workgroups(t_count, 1, 1)
        cp.end()
        self.device.queue.submit([enc.finish()])
        probs = np.frombuffer(bytes(self.device.queue.read_buffer(p_buf)), np.float32).reshape(t_count, e_count).copy()
        idx = np.frombuffer(bytes(self.device.queue.read_buffer(i_buf)), np.uint32).reshape(t_count, k).astype(np.int64)
        weights = np.frombuffer(bytes(self.device.queue.read_buffer(w_buf)), np.float32).reshape(t_count, k).copy()
        return probs, idx, weights

    def balance(self, probs: np.ndarray, idx: np.ndarray, k: int) -> float:
        t_count, e_count = probs.shape
        p_buf = self._buf(probs.nbytes, np.ascontiguousarray(probs, np.float32).tobytes())
        i_buf = self._buf(idx.size * 4, np.ascontiguousarray(idx, np.uint32).tobytes())
        a_buf = self._buf(4)
        u_buf = self._uniform(t_count, e_count, k, 0)
        bind = self._bind(self._balance, [p_buf, i_buf, a_buf, u_buf])
        enc = self.device.create_command_encoder()
        cp = enc.begin_compute_pass()
        cp.set_pipeline(self._balance)
        cp.set_bind_group(0, bind)
        cp.dispatch_workgroups(1, 1, 1)
        cp.end()
        self.device.queue.submit([enc.finish()])
        return float(np.frombuffer(bytes(self.device.queue.read_buffer(a_buf)), np.float32)[0])


def main() -> int:
    """Self-check: 32 tokens over 8 experts, top-2 softmax routing, balance loss vs reference."""
    rng = np.random.default_rng(0)
    logits = rng.standard_normal((32, 8)).astype(np.float32) * 2.0
    gpu = MoeRouterGpu()
    probs, idx, weights = gpu.route(logits, k=2)
    aux = gpu.balance(probs, idx, k=2)
    ref_probs, ref_idx, ref_w, ref_aux = router_reference(logits, k=2)
    assert np.array_equal(idx, ref_idx), "top-K indices differ"
    assert np.allclose(weights, ref_w, atol=1e-5)
    assert abs(aux - ref_aux) < 1e-4, (aux, ref_aux)
    print("MOE_ROUTER_GPU_SELFTEST: PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
