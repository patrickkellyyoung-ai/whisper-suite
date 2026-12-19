"""SILICON-186: WGSL Top-K / Top-P / Min-P / Temperature GPU Sampler shader.

One kernel distribution per workgroup (``MAX_VOCAB`` tokens max,
256 threads): temperature-scaled softmax in workgroup memory, then
top-k / min-p value thresholds and top-p nucleus selection over a
lane-0 sorted copy, mask + renormalize, prefix-sum CDF, and a
single-draw inverse-CDF sample per row against a host-supplied
uniform. The host mirror (:func:`cpu_sample`) implements identical
semantics in NumPy so GPU/CPU parity is testable token-for-token
with the same uniforms. Zero llama.cpp dependency.
"""
from __future__ import annotations

import math

import numpy as np

from atlas.silicon.wgpu_driver import WgpuComputeDriver

MAX_VOCAB = 512

SAMPLER_WGSL = r"""
struct Params {
    rows: u32,
    vocab: u32,
    top_k: u32,
    _pad0: u32,
    temperature: f32,
    top_p: f32,
    min_p: f32,
    _pad1: u32,
};

@group(0) @binding(0) var<storage, read> logits: array<f32>;
@group(0) @binding(1) var<storage, read> uniforms: array<f32>;
@group(0) @binding(2) var<storage, read_write> tokens: array<u32>;
@group(0) @binding(3) var<storage, read_write> probs_out: array<f32>;
@group(0) @binding(4) var<uniform> params: Params;

var<workgroup> probs: array<f32, 512>;
var<workgroup> sorted_p: array<f32, 512>;
var<workgroup> sorted_i: array<u32, 512>;
var<workgroup> cdf: array<f32, 512>;
var<workgroup> red: array<f32, 4>;

@compute @workgroup_size(256)
fn sample_f32(@builtin(workgroup_id) wg_id: vec3<u32>,
              @builtin(local_invocation_id) lid_: vec3<u32>) {
    let row = wg_id.x;
    if (row >= params.rows) { return; }
    let lid = lid_.x;
    let vocab = params.vocab;
    let base = row * vocab;

    // Phase 1: max of scaled logits (lane 0; vocab <= 512).
    if (lid == 0u) {
        var mx: f32 = -1.0e30;
        for (var i: u32 = 0u; i < vocab; i++) {
            mx = max(mx, logits[base + i] / params.temperature);
        }
        red[0] = mx;
    }
    workgroupBarrier();

    // Phase 2: temperature softmax into workgroup probs.
    for (var i = lid; i < vocab; i += 256u) {
        probs[i] = exp(logits[base + i] / params.temperature - red[0]);
    }
    workgroupBarrier();

    // Phase 3 (lane 0): normalize, sort descending, thresholds.
    if (lid == 0u) {
        var sum: f32 = 0.0;
        for (var i: u32 = 0u; i < vocab; i++) { sum += probs[i]; }
        let inv = 1.0 / sum;
        for (var i: u32 = 0u; i < vocab; i++) {
            probs[i] = probs[i] * inv;
            sorted_p[i] = probs[i];
            sorted_i[i] = i;
        }
        // Insertion sort descending by probability (vocab <= 512).
        for (var i: u32 = 1u; i < vocab; i++) {
            let p = sorted_p[i];
            let id = sorted_i[i];
            var j: i32 = i32(i) - 1;
            loop {
                if (j < 0) { break; }
                if (sorted_p[u32(j)] >= p) { break; }
                sorted_p[u32(j) + 1u] = sorted_p[u32(j)];
                sorted_i[u32(j) + 1u] = sorted_i[u32(j)];
                j -= 1;
            }
            sorted_p[u32(j) + 1u] = p;
            sorted_i[u32(j) + 1u] = id;
        }
        var topk_thresh: f32 = 0.0;
        if (params.top_k > 0u && params.top_k < vocab) {
            topk_thresh = sorted_p[params.top_k - 1u];
        }
        red[1] = topk_thresh;
        red[2] = sorted_p[0] * params.min_p;
        // Nucleus prefix sums over the sorted probabilities.
        var cum: f32 = 0.0;
        for (var i: u32 = 0u; i < vocab; i++) {
            cdf[i] = cum;  // cum_before for rank i
            cum += sorted_p[i];
        }
        red[3] = cum;
    }
    workgroupBarrier();

    // Phase 4: mask by rank/top-k/min-p, scatter renormalized probs.
    for (var r = lid; r < vocab; r += 256u) {
        let tok = sorted_i[r];
        var keep = cdf[r] < params.top_p;
        if (params.top_k > 0u && sorted_p[r] < red[1]) { keep = false; }
        if (probs[tok] < red[2]) { keep = false; }
        if (keep) {
            probs_out[base + tok] = probs[tok];
        } else {
            probs_out[base + tok] = 0.0;
            probs[tok] = 0.0;
        }
    }
    workgroupBarrier();

    // Phase 5 (lane 0): masked CDF in vocab order + inverse-CDF draw.
    if (lid == 0u) {
        var acc: f32 = 0.0;
        for (var i: u32 = 0u; i < vocab; i++) {
            acc += probs[i];
            cdf[i] = acc;
        }
        let draw_target = uniforms[row] * acc;
        var chosen: u32 = vocab - 1u;
        for (var i: u32 = 0u; i < vocab; i++) {
            if (cdf[i] > draw_target) { chosen = i; break; }
        }
        tokens[row] = chosen;
        red[3] = acc;
    }
    workgroupBarrier();

    // Phase 6: renormalize masked probs by the masked total.
    for (var i = lid; i < vocab; i += 256u) {
        if (red[3] > 0.0) {
            probs_out[base + i] = probs_out[base + i] / red[3];
        }
    }
}
"""


class SamplerError(ValueError):
    pass


def _validate(logits: np.ndarray, temperature: float, top_k: int,
              top_p: float, min_p: float):
    if logits.ndim != 2:
        raise SamplerError(f"logits must be 2-D (rows, vocab), got shape {logits.shape}")
    if logits.shape[1] > MAX_VOCAB:
        raise SamplerError(f"vocab {logits.shape[1]} exceeds MAX_VOCAB={MAX_VOCAB}")
    if temperature <= 0:
        raise SamplerError(f"temperature must be > 0 (use top_k=1 for greedy), got {temperature}")
    if not (0 < top_p <= 1.0):
        raise SamplerError(f"top_p must be in (0, 1], got {top_p}")
    if not (0.0 <= min_p <= 1.0):
        raise SamplerError(f"min_p must be in [0, 1], got {min_p}")
    if top_k < 0:
        raise SamplerError(f"top_k must be >= 0 (0 = disabled), got {top_k}")


def cpu_sample(logits: np.ndarray, *, temperature: float = 1.0, top_k: int = 0,
               top_p: float = 1.0, min_p: float = 0.0,
               uniforms: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """NumPy mirror of the WGSL sampler. Returns (tokens, renormalized_probs)."""
    logits = np.asarray(logits, dtype=np.float64)
    _validate(logits.astype(np.float32), temperature, top_k, top_p, min_p)
    rows, vocab = logits.shape
    uniforms = np.asarray(uniforms, dtype=np.float64).reshape(-1)
    if uniforms.size != rows:
        raise SamplerError(f"uniforms must have one value per row ({rows}), got {uniforms.size}")
    scaled = logits / temperature
    scaled = scaled - scaled.max(axis=-1, keepdims=True)
    probs = np.exp(scaled)
    probs /= probs.sum(axis=-1, keepdims=True)

    order = np.argsort(-probs, axis=1)
    sorted_probs = np.take_along_axis(probs, order, axis=1)
    cum_before = np.concatenate(
        [np.zeros((rows, 1)), np.cumsum(sorted_probs, axis=1)[:, :-1]], axis=1)
    keep_sorted = cum_before < top_p
    if top_k and top_k < vocab:
        keep_sorted &= sorted_probs >= sorted_probs[:, top_k - 1:top_k]
    if min_p > 0:
        keep_sorted &= sorted_probs >= (sorted_probs[:, :1] * min_p)

    masked = np.zeros_like(probs)
    np.put_along_axis(masked, order, np.where(keep_sorted, sorted_probs, 0.0), axis=1)
    totals = masked.sum(axis=1, keepdims=True)
    totals = np.where(totals > 0, totals, 1.0)
    renormalized = masked / totals

    cdf = np.cumsum(renormalized, axis=1)
    tokens = np.array([
        int(np.searchsorted(cdf[r], uniforms[r] * cdf[r, -1], side="left"))
        if cdf[r, -1] > 0 else int(np.argmax(probs[r]))
        for r in range(rows)], dtype=np.int64)
    tokens = np.minimum(tokens, vocab - 1)
    return tokens, renormalized.astype(np.float32)


class GpuSampler:
    """Executes SAMPLER_WGSL on a wgpu driver with CPU-identical semantics."""

    def __init__(self, driver: WgpuComputeDriver):
        self._drv = driver
        self._pipeline = driver.compile_compute(SAMPLER_WGSL, entry_point="sample_f32")

    def sample(self, logits: np.ndarray, *, temperature: float = 1.0,
               top_k: int = 0, top_p: float = 1.0, min_p: float = 0.0,
               uniforms: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        logits = np.ascontiguousarray(logits, dtype=np.float32)
        _validate(logits, temperature, top_k, top_p, min_p)
        rows, vocab = logits.shape
        uniforms = np.ascontiguousarray(uniforms, dtype=np.float32).reshape(-1)
        if uniforms.size != rows:
            raise SamplerError(
                f"uniforms must have one value per row ({rows}), got {uniforms.size}")
        params = np.zeros(1, dtype=[("rows", "<u4"), ("vocab", "<u4"),
                                    ("top_k", "<u4"), ("pad0", "<u4"),
                                    ("temperature", "<f4"), ("top_p", "<f4"),
                                    ("min_p", "<f4"), ("pad1", "<u4")])
        params["rows"], params["vocab"], params["top_k"] = rows, vocab, int(top_k)
        params["temperature"], params["top_p"], params["min_p"] = \
            float(temperature), float(top_p), float(min_p)

        drv = self._drv
        bl = drv.create_storage_buffer(logits, read_only=True)
        bu = drv.create_storage_buffer(uniforms, read_only=True)
        bt = drv.create_empty_storage_buffer(max(4, rows * 4))
        bp = drv.create_empty_storage_buffer(logits.nbytes)
        bparams = drv.create_uniform_buffer(params)
        drv.dispatch(self._pipeline, [bl, bu, bt, bp, bparams], (rows, 1, 1))
        tokens = drv.read_buffer(bt, np.uint32, (rows,))
        probs = drv.read_buffer(bp, np.float32, (rows, vocab))
        return tokens.astype(np.int64), probs


def sample_gpu(driver: WgpuComputeDriver, logits: np.ndarray, **kwargs):
    return GpuSampler(driver).sample(logits, **kwargs)


__all__ = [
    "SamplerError", "MAX_VOCAB", "SAMPLER_WGSL", "cpu_sample",
    "GpuSampler", "sample_gpu",
]
