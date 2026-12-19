"""MoE sparse expert gather-scatter and weighted combine (WGSL kernels + launcher).

Given routed tokens (from the top-K router), dispatch works in three steps:

  1. plan (host): the (token, slot) pairs are grouped by expert, so every expert sees a
     contiguous block of rows. slot_of[t*K + j] gives each pair's row in that layout, or
     DROPPED when the expert is over capacity.
  2. gather (GPU): rows of x are copied into expert-grouped order, gathered[s] = x[tok[s]].
  3. combine (GPU): each token sums its K expert outputs weighted by the router weights,
     out[t] = sum_j w[t, j] * expert_out[slot_of[t*K + j]]; dropped pairs add nothing.

Expert computation itself (the expert MLP) is not part of this kernel: the caller supplies
expert_out for the gathered rows. Tests use a per-expert scale to stand in for the expert.

Deliverable: whisper_atlas/atlas/native/runtime/moe_expert_dispatch.py
"""
from __future__ import annotations

import struct
import sys

import numpy as np

DROPPED = 0xFFFFFFFF
WORKGROUP = 64

GATHER_WGSL = """
struct Params {
    slots: u32,
    dim: u32,
    pad0: u32,
    pad1: u32,
};

@group(0) @binding(0) var<storage, read> x: array<f32>;
@group(0) @binding(1) var<storage, read> tok: array<u32>;
@group(0) @binding(2) var<storage, read_write> gathered: array<f32>;
@group(0) @binding(3) var<uniform> params: Params;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= params.slots * params.dim) {
        return;
    }
    let s = i / params.dim;
    let d = i % params.dim;
    gathered[i] = x[tok[s] * params.dim + d];
}
"""

COMBINE_WGSL = """
struct Params {
    tokens: u32,
    dim: u32,
    k: u32,
    pad: u32,
};

@group(0) @binding(0) var<storage, read> expert_out: array<f32>;
@group(0) @binding(1) var<storage, read> slot_of: array<u32>;
@group(0) @binding(2) var<storage, read> weights: array<f32>;
@group(0) @binding(3) var<storage, read_write> out: array<f32>;
@group(0) @binding(4) var<uniform> params: Params;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= params.tokens * params.dim) {
        return;
    }
    let t = i / params.dim;
    let d = i % params.dim;
    var acc: f32 = 0.0;
    for (var j: u32 = 0u; j < params.k; j = j + 1u) {
        let s = slot_of[t * params.k + j];
        if (s != 0xffffffffu) {
            acc = acc + weights[t * params.k + j] * expert_out[s * params.dim + d];
        }
    }
    out[i] = acc;
}
"""


def build_plan(idx: np.ndarray, num_experts: int, capacity: int | None = None):
    """Group (token, slot) pairs by expert. Returns (tok, slot_of, counts).

    tok[s]     : token index of gathered row s
    slot_of[p] : gathered row for pair p = t*K + j, or DROPPED when over capacity
    counts[e]  : rows kept for expert e
    Pairs are placed in (expert, token, slot) order; the first `capacity` pairs per expert are kept.
    """
    idx = np.asarray(idx, dtype=np.int64)
    if idx.ndim != 2:
        raise ValueError("idx must be [tokens, k]")
    t_count, k = idx.shape
    if idx.size and (idx.min() < 0 or idx.max() >= num_experts):
        raise ValueError("expert index out of range")
    if capacity is not None and capacity < 0:
        raise ValueError("capacity must be non-negative")
    slot_of = np.full(t_count * k, DROPPED, dtype=np.uint32)
    tok = []
    counts = np.zeros(num_experts, dtype=np.int64)
    next_slot = 0
    for e in range(num_experts):
        for t in range(t_count):
            for j in range(k):
                if idx[t, j] != e:
                    continue
                if capacity is not None and counts[e] >= capacity:
                    continue
                slot_of[t * k + j] = next_slot
                tok.append(t)
                next_slot += 1
                counts[e] += 1
    return np.array(tok, dtype=np.uint32), slot_of, counts


def dispatch_reference(x, idx, weights, expert_scale, capacity=None):
    """CPU reference: out[t] = sum_j w[t,j] * scale[e] * x[t] over kept pairs."""
    x = np.asarray(x, dtype=np.float32)
    t_count, k = np.asarray(idx).shape
    out = np.zeros_like(x)
    _, slot_of, counts = build_plan(idx, len(expert_scale), capacity)
    for t in range(t_count):
        for j in range(k):
            if slot_of[t * k + j] == DROPPED:
                continue
            e = int(idx[t, j])
            out[t] += np.float32(weights[t, j]) * np.float32(expert_scale[e]) * x[t]
    return out


class MoeDispatchGpu:
    """Gather and combine kernels on a WebGPU adapter."""

    def __init__(self, power_preference: str = "high-performance"):
        import wgpu

        self._wgpu = wgpu
        adapter = wgpu.gpu.request_adapter_sync(power_preference=power_preference)
        if adapter is None:
            raise RuntimeError("no WebGPU adapter available")
        self.adapter_info = dict(adapter.info)
        self.device = adapter.request_device_sync()
        self._gather = self.device.create_compute_pipeline(
            layout="auto",
            compute={"module": self.device.create_shader_module(code=GATHER_WGSL), "entry_point": "main"},
        )
        self._combine = self.device.create_compute_pipeline(
            layout="auto",
            compute={"module": self.device.create_shader_module(code=COMBINE_WGSL), "entry_point": "main"},
        )

    def _buf(self, data: bytes | None, size: int = 0, readback: bool = False):
        wgpu = self._wgpu
        usage = wgpu.BufferUsage.STORAGE | (wgpu.BufferUsage.COPY_SRC if readback else 0)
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
            entries=[{"binding": i, "resource": {"buffer": b, "offset": 0, "size": b.size}}
                     for i, b in enumerate(entries)],
        )

    def _run(self, pipe, bind, groups):
        enc = self.device.create_command_encoder()
        cp = enc.begin_compute_pass()
        cp.set_pipeline(pipe)
        cp.set_bind_group(0, bind)
        cp.dispatch_workgroups(groups, 1, 1)
        cp.end()
        self.device.queue.submit([enc.finish()])

    def gather(self, x: np.ndarray, tok: np.ndarray) -> np.ndarray:
        x = np.ascontiguousarray(x, dtype=np.float32)
        t_count, dim = x.shape
        slots = int(tok.size)
        if slots == 0:
            return np.zeros((0, dim), dtype=np.float32)
        x_b = self._buf(x.tobytes())
        tok_b = self._buf(np.ascontiguousarray(tok, np.uint32).tobytes())
        out_size = slots * dim * 4
        out_b = self._buf(None, out_size, readback=True)
        p_b = self._uniform(slots, dim, 0, 0)
        self._run(self._gather, self._bind(self._gather, [x_b, tok_b, out_b, p_b]),
                  (slots * dim + WORKGROUP - 1) // WORKGROUP)
        data = self.device.queue.read_buffer(out_b)
        return np.frombuffer(bytes(data), np.float32).reshape(slots, dim).copy()

    def combine(self, expert_out: np.ndarray, slot_of: np.ndarray, weights: np.ndarray,
                tokens: int, k: int) -> np.ndarray:
        eo = np.ascontiguousarray(expert_out, dtype=np.float32)
        dim = eo.shape[1] if eo.ndim == 2 and eo.size else 0
        if dim == 0:
            raise ValueError("expert_out must be a non-empty [slots, dim] array")
        eo_b = self._buf(eo.tobytes())
        slot_b = self._buf(np.ascontiguousarray(slot_of, np.uint32).tobytes())
        w_b = self._buf(np.ascontiguousarray(weights, np.float32).tobytes())
        out_size = tokens * dim * 4
        out_b = self._buf(None, out_size, readback=True)
        p_b = self._uniform(tokens, dim, k, 0)
        self._run(self._combine, self._bind(self._combine, [eo_b, slot_b, w_b, out_b, p_b]),
                  (tokens * dim + WORKGROUP - 1) // WORKGROUP)
        data = self.device.queue.read_buffer(out_b)
        return np.frombuffer(bytes(data), np.float32).reshape(tokens, dim).copy()


def main() -> int:
    """Self-check: 16 tokens, dim 32, 4 experts, top-2, expert e scales its input by (e+1)."""
    rng = np.random.default_rng(0)
    t, dim, e_count, k = 16, 32, 4, 2
    x = rng.standard_normal((t, dim)).astype(np.float32)
    idx = np.argsort(rng.standard_normal((t, e_count)), axis=1)[:, :k]
    w = rng.uniform(0.1, 1.0, size=(t, k)).astype(np.float32)
    w = w / w.sum(axis=1, keepdims=True)
    scale = np.arange(1, e_count + 1, dtype=np.float32)

    gpu = MoeDispatchGpu()
    tok, slot_of, counts = build_plan(idx, e_count)
    gathered = gpu.gather(x, tok)
    expert_out = gathered * scale[np.repeat(np.arange(e_count), counts)][:, None]
    out = gpu.combine(expert_out, slot_of, w, t, k)
    ref = dispatch_reference(x, idx, w, scale)
    assert np.allclose(out, ref, rtol=1e-4, atol=1e-4), float(np.abs(out - ref).max())
    print("MOE_EXPERT_DISPATCH_SELFTEST: PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
