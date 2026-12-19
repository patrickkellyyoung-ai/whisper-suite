"""SILICON-185: WGSL Top-K MoE Router & Hybrid GPU/CPU Expert Dispatcher.

Routing runs as a WGSL compute kernel through the universal wgpu
bridge: one workgroup per token computes gate logits over all
experts (``E <= 64``), applies temperature softmax in workgroup
memory, extracts the top-k experts by repeated argmax, and
renormalizes their weights — outputting ``(expert_ids, weights)``
with shapes ``(tokens, k)``. Expert evaluation is the hybrid half:
:func:`dispatch_experts` groups tokens by expert and runs each
expert's MLP on CPU (numpy), accumulating router-weighted outputs,
with per-expert call/token statistics. This mirrors production
MoE serving where routing is tiny and latency-critical (GPU) while
experts are streamed/placed independently (here: CPU-resident).
Zero llama.cpp.
"""
from __future__ import annotations

import numpy as np

from atlas.silicon.wgpu_driver import WgpuComputeDriver, get_wgpu_driver

MAX_EXPERTS = 64

ROUTER_WGSL = r"""
struct Params {
    tokens: u32,
    experts: u32,
    dim: u32,
    top_k: u32,
    temperature: f32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
};

@group(0) @binding(0) var<storage, read> hidden: array<f32>;
@group(0) @binding(1) var<storage, read> router_w: array<f32>;
@group(0) @binding(2) var<storage, read_write> expert_ids: array<u32>;
@group(0) @binding(3) var<storage, read_write> weights: array<f32>;
@group(0) @binding(4) var<uniform> params: Params;

var<workgroup> probs: array<f32, 64>;
var<workgroup> chosen: array<u32, 8>;
var<workgroup> red: array<f32, 2>;

@compute @workgroup_size(64)
fn route_moe(@builtin(workgroup_id) wg_id: vec3<u32>,
             @builtin(local_invocation_id) lid_: vec3<u32>) {
    let token = wg_id.x;
    if (token >= params.tokens) { return; }
    let lid = lid_.x;
    let dim = params.dim;
    let experts = params.experts;
    let base = token * dim;

    // Gate logits: lane-strided dot products into workgroup probs[].
    for (var e = lid; e < experts; e += 64u) {
        var acc: f32 = 0.0;
        for (var j: u32 = 0u; j < dim; j++) {
            acc += hidden[base + j] * router_w[e * dim + j];
        }
        probs[e] = acc / params.temperature;
    }
    workgroupBarrier();

    // Lane 0: softmax (max/sum), then repeated argmax extraction.
    if (lid == 0u) {
        var mx: f32 = -1.0e30;
        for (var e: u32 = 0u; e < experts; e++) { mx = max(mx, probs[e]); }
        var sum: f32 = 0.0;
        for (var e: u32 = 0u; e < experts; e++) {
            probs[e] = exp(probs[e] - mx);
            sum += probs[e];
        }
        for (var e: u32 = 0u; e < experts; e++) { probs[e] = probs[e] / sum; }

        var picked_sum: f32 = 0.0;
        for (var slot: u32 = 0u; slot < params.top_k; slot++) {
            var best: u32 = 0u;
            var best_p: f32 = -1.0;
            for (var e: u32 = 0u; e < experts; e++) {
                if (probs[e] > best_p) { best_p = probs[e]; best = e; }
            }
            chosen[slot] = best;
            expert_ids[token * params.top_k + slot] = best;
            weights[token * params.top_k + slot] = best_p;
            picked_sum += best_p;
            probs[best] = -1.0;
        }
        red[0] = picked_sum;
    }
    workgroupBarrier();

    // Renormalize the chosen weights in place (params.top_k <= 8).
    for (var slot = lid; slot < params.top_k; slot += 64u) {
        weights[token * params.top_k + slot] = weights[token * params.top_k + slot] / red[0];
    }
}
"""


class MoeError(ValueError):
    pass


def _validate(hidden, router_w, top_k, temperature):
    hidden = np.asarray(hidden, dtype=np.float32)
    router_w = np.asarray(router_w, dtype=np.float32)
    if hidden.ndim != 2 or router_w.ndim != 2:
        raise MoeError("hidden and router_w must be 2-D (tokens, dim) / (experts, dim)")
    if hidden.shape[1] != router_w.shape[1]:
        raise MoeError(
            f"dim mismatch: hidden dim {hidden.shape[1]} vs router dim {router_w.shape[1]}")
    experts = router_w.shape[0]
    if experts > MAX_EXPERTS:
        raise MoeError(f"experts {experts} exceeds MAX_EXPERTS={MAX_EXPERTS}")
    if not (1 <= int(top_k) <= min(8, experts)):
        raise MoeError(f"top_k must be in 1..{min(8, experts)}, got {top_k}")
    if temperature <= 0:
        raise MoeError(f"temperature must be > 0, got {temperature}")
    return hidden, router_w, experts


def cpu_route(hidden, router_w, *, top_k: int = 2,
              temperature: float = 1.0) -> tuple[np.ndarray, np.ndarray]:
    """NumPy mirror of ROUTER_WGSL. Returns (ids int64, weights float32)."""
    hidden, router_w, experts = _validate(hidden, router_w, top_k, temperature)
    logits = hidden.astype(np.float64) @ router_w.astype(np.float64).T / temperature
    logits -= logits.max(axis=-1, keepdims=True)
    probs = np.exp(logits)
    probs /= probs.sum(axis=-1, keepdims=True)
    order = np.argsort(-probs, axis=1, kind="stable")[:, :top_k]
    picked = np.take_along_axis(probs, order, axis=1)
    weights = picked / picked.sum(axis=1, keepdims=True)
    return order.astype(np.int64), weights.astype(np.float32)


class GpuMoeRouter:
    def __init__(self, driver: WgpuComputeDriver):
        self._drv = driver
        self._pipeline = driver.compile_compute(ROUTER_WGSL, entry_point="route_moe")

    def route(self, hidden, router_w, *, top_k: int = 2,
              temperature: float = 1.0) -> tuple[np.ndarray, np.ndarray]:
        hidden, router_w, experts = _validate(hidden, router_w, top_k, temperature)
        tokens, dim = hidden.shape
        params = np.zeros(1, dtype=[("tokens", "<u4"), ("experts", "<u4"),
                                    ("dim", "<u4"), ("top_k", "<u4"),
                                    ("temperature", "<f4"), ("p0", "<u4"),
                                    ("p1", "<u4"), ("p2", "<u4")])
        params["tokens"], params["experts"] = tokens, experts
        params["dim"], params["top_k"] = dim, int(top_k)
        params["temperature"] = float(temperature)

        drv = self._drv
        bh = drv.create_storage_buffer(np.ascontiguousarray(hidden), read_only=True)
        br = drv.create_storage_buffer(np.ascontiguousarray(router_w), read_only=True)
        bi = drv.create_empty_storage_buffer(max(4, tokens * int(top_k) * 4))
        bw = drv.create_empty_storage_buffer(max(4, tokens * int(top_k) * 4))
        bp = drv.create_uniform_buffer(params)
        drv.dispatch(self._pipeline, [bh, br, bi, bw, bp], (tokens, 1, 1))
        ids = drv.read_buffer(bi, np.uint32, (tokens, int(top_k))).astype(np.int64)
        weights = drv.read_buffer(bw, np.float32, (tokens, int(top_k)))
        return ids, weights


def route_tokens_gpu(driver: WgpuComputeDriver, hidden, router_w, **kwargs):
    return GpuMoeRouter(driver).route(hidden, router_w, **kwargs)


def _silu(x: np.ndarray) -> np.ndarray:
    return x / (1.0 + np.exp(-x))


def dispatch_experts(hidden: np.ndarray, expert_ids: np.ndarray, weights: np.ndarray,
                     experts) -> tuple[np.ndarray, dict]:
    """Run each token through its routed experts (CPU) and combine.

    ``experts`` is a sequence of ``(W1, W2)`` numpy arrays (no biases):
    ``expert(x) = W2 @ silu(W1 @ x)``. Returns ``(output, stats)`` where
    stats maps expert index -> {calls, tokens}.
    """
    hidden = np.asarray(hidden, dtype=np.float64)
    expert_ids = np.asarray(expert_ids)
    weights = np.asarray(weights, dtype=np.float64)
    if hidden.ndim != 2 or expert_ids.shape != weights.shape \
            or expert_ids.shape[0] != hidden.shape[0]:
        raise MoeError("shape mismatch between hidden, expert_ids and weights")
    n_experts = len(experts)
    if expert_ids.size and (expert_ids.min() < 0 or expert_ids.max() >= n_experts):
        raise MoeError(f"expert id out of range for {n_experts} experts")
    out = np.zeros_like(hidden)
    stats: dict[int, dict] = {}
    tokens, top_k = expert_ids.shape
    for e in range(n_experts):
        rows, slots = np.where(expert_ids == e)
        if rows.size == 0:
            continue
        w1, w2 = (np.asarray(m, dtype=np.float64) for m in experts[e])
        x = hidden[rows]
        y = _silu(x @ w1) @ w2
        out[rows] += weights[rows, slots][:, None] * y
        stats[e] = {"calls": 1, "tokens": int(rows.size)}
    return out.astype(np.float32), stats


def get_gpu_router(prefer_vendor: str = "NVIDIA", prefer_backend: str = "Vulkan"):
    return GpuMoeRouter(get_wgpu_driver(prefer_vendor=prefer_vendor,
                                        prefer_backend=prefer_backend))


__all__ = [
    "MoeError", "MAX_EXPERTS", "ROUTER_WGSL", "cpu_route",
    "GpuMoeRouter", "route_tokens_gpu", "dispatch_experts", "get_gpu_router",
]
