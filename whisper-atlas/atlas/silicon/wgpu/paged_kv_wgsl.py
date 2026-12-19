"""SILICON-183: WGSL Paged KV Cache & Q8_0 Quantized KV Cache scatter/gather shaders.

WGSL twins of the NVRTC CUDA kernels in ``atlas.silicon.paged_kv``,
runnable on any wgpu backend (Vulkan/DX12/Metal) through the
universal driver:

* ``kv_scatter_f32`` / ``kv_gather_f32`` — block-table addressed
  copy of one token's K (or V) vector into/out of the paged pool.
* ``kv_quantize_scatter_q8`` — Q8_0 quantization at scatter time:
  per-32 superblock scales (``maxabs/127``), int8 values bit-packed
  into the u32 pool, scales in a parallel f32 pool.
* ``kv_dequantize_gather_q8`` — block-table gather + dequantize.

:class:`WgpuPagedKVCache` mirrors the reference cache's host-side
semantics (free-list block allocation, per-sequence block tables,
append/gather) with WGSL execution; CPU mirrors in this module
define the exact bit-level contract (round-half-even via WGSL
``round``, clamp [-127, 127], zero-vector scale 0).
"""
from __future__ import annotations

import numpy as np

from atlas.silicon.wgpu_driver import WgpuComputeDriver, get_wgpu_driver

Q8_BLOCK = 32
MAX_VEC = 4096


class PagedKvError(ValueError):
    pass


SCATTER_WGSL = r"""
struct Params {
    block_id: u32,
    slot: u32,
    block_size: u32,
    vec_len: u32,
};

@group(0) @binding(0) var<storage, read_write> pool: array<f32>;
@group(0) @binding(1) var<storage, read> src: array<f32>;
@group(0) @binding(2) var<uniform> params: Params;

@compute @workgroup_size(256)
fn kv_scatter_f32(@builtin(local_invocation_id) lid_: vec3<u32>) {
    let dst_base = ((params.block_id * params.block_size) + params.slot) * params.vec_len;
    for (var i = lid_.x; i < params.vec_len; i += 256u) {
        pool[dst_base + i] = src[i];
    }
}
"""

GATHER_WGSL = r"""
struct Params {
    seq_len: u32,
    block_size: u32,
    vec_len: u32,
    _pad: u32,
};

@group(0) @binding(0) var<storage, read> pool: array<f32>;
@group(0) @binding(1) var<storage, read> block_table: array<u32>;
@group(0) @binding(2) var<storage, read_write> out: array<f32>;
@group(0) @binding(3) var<uniform> params: Params;

@compute @workgroup_size(256)
fn kv_gather_f32(@builtin(workgroup_id) wg_id: vec3<u32>,
                 @builtin(local_invocation_id) lid_: vec3<u32>) {
    let tok = wg_id.x;
    if (tok >= params.seq_len) { return; }
    let blk = block_table[tok / params.block_size];
    let slot = tok % params.block_size;
    let src_base = ((blk * params.block_size) + slot) * params.vec_len;
    let dst_base = tok * params.vec_len;
    for (var i = lid_.x; i < params.vec_len; i += 256u) {
        out[dst_base + i] = pool[src_base + i];
    }
}
"""

QUANTIZE_WGSL = r"""
struct Params {
    block_id: u32,
    slot: u32,
    block_size: u32,
    vec_len: u32,
    words_per_token: u32,
    sb_per_token: u32,
    _pad0: u32,
    _pad1: u32,
};

@group(0) @binding(0) var<storage, read> src: array<f32>;
@group(0) @binding(1) var<storage, read_write> qpool: array<u32>;
@group(0) @binding(2) var<storage, read_write> scales: array<f32>;
@group(0) @binding(3) var<uniform> params: Params;

var<workgroup> qv: array<i32, 32>;
var<workgroup> red: array<f32, 1>;

@compute @workgroup_size(256)
fn kv_quantize_scatter_q8(@builtin(local_invocation_id) lid_: vec3<u32>) {
    let lid = lid_.x;
    let token_base = (params.block_id * params.block_size + params.slot);
    // One superblock at a time (lanes 0..31 active): avoids shared-array
    // races between superblock groups sharing qv[].
    for (var sb: u32 = 0u; sb < params.sb_per_token; sb++) {
        let base = sb * 32u;
        var v: f32 = 0.0;
        if (lid < 32u && base + lid < params.vec_len) {
            v = src[base + lid];
        }
        if (lid < 32u) {
            qv[lid] = i32(abs(v) * 1000000.0);
        }
        workgroupBarrier();
        if (lid == 0u) {
            var mx: f32 = 0.0;
            for (var j: u32 = 0u; j < 32u; j++) {
                mx = max(mx, f32(qv[j]) / 1000000.0);
            }
            red[0] = mx / 127.0;
            scales[token_base * params.sb_per_token + sb] = red[0];
        }
        workgroupBarrier();
        let scale = red[0];
        var q: i32 = 0;
        if (scale > 0.0) {
            q = clamp(i32(round(v / scale)), -127, 127);
        }
        if (lid < 32u) {
            qv[lid] = q;
        }
        workgroupBarrier();
        if (lid == 0u) {
            for (var wseq: u32 = 0u; wseq < 8u; wseq++) {
                var word: u32 = 0u;
                for (var b: u32 = 0u; b < 4u; b++) {
                    let byte = u32(qv[wseq * 4u + b]) & 0xFFu;
                    word = word | (byte << (8u * b));
                }
                qpool[token_base * params.words_per_token + sb * 8u + wseq] = word;
            }
        }
        workgroupBarrier();
    }
}
"""

DEQUANTIZE_WGSL = r"""
struct Params {
    seq_len: u32,
    block_size: u32,
    vec_len: u32,
    words_per_token: u32,
    sb_per_token: u32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
};

@group(0) @binding(0) var<storage, read> qpool: array<u32>;
@group(0) @binding(1) var<storage, read> scales: array<f32>;
@group(0) @binding(2) var<storage, read> block_table: array<u32>;
@group(0) @binding(3) var<storage, read_write> out: array<f32>;
@group(0) @binding(4) var<uniform> params: Params;

@compute @workgroup_size(256)
fn kv_dequantize_gather_q8(@builtin(workgroup_id) wg_id: vec3<u32>,
                           @builtin(local_invocation_id) lid_: vec3<u32>) {
    let tok = wg_id.x;
    if (tok >= params.seq_len) { return; }
    let blk = block_table[tok / params.block_size];
    let slot = tok % params.block_size;
    let token_base = blk * params.block_size + slot;
    for (var i = lid_.x; i < params.vec_len; i += 256u) {
        let sb = i / 32u;
        let lane = i % 32u;
        let word = qpool[token_base * params.words_per_token + sb * 8u + lane / 4u];
        let byte = (word >> (8u * (lane % 4u))) & 0xFFu;
        var q: i32 = i32(byte);
        if (q >= 128) { q = q - 256; }
        let scale = scales[token_base * params.sb_per_token + sb];
        out[tok * params.vec_len + i] = f32(q) * scale;
    }
}
"""


def _uniform_u32(*values: int) -> np.ndarray:
    arr = np.zeros(1, dtype=np.dtype([("v", "<u4", (len(values),))]))
    arr["v"] = values
    return arr


def _uniform_mixed(u32_values: list[int], f32_values: list[float]) -> np.ndarray:
    names = [(f"u{i}", "<u4") for i in range(len(u32_values))] + \
            [(f"f{i}", "<f4") for i in range(len(f32_values))]
    arr = np.zeros(1, dtype=np.dtype(names))
    for i, value in enumerate(u32_values):
        arr[f"u{i}"] = value
    for i, value in enumerate(f32_values):
        arr[f"f{i}"] = value
    return arr


# ---------------------------------------------------------------------------
# CPU mirrors (bit-level contract)
# ---------------------------------------------------------------------------

def cpu_scatter(pool: np.ndarray, src: np.ndarray, block_id: int, slot: int,
                block_size: int) -> np.ndarray:
    flat = pool.reshape(-1, pool.shape[-1]).copy()
    flat[block_id * block_size + slot] = src
    return flat.reshape(pool.shape)


def cpu_gather(pool: np.ndarray, block_table, seq_len: int,
               block_size: int) -> np.ndarray:
    vec_len = pool.shape[-1]
    flat = pool.reshape(-1, vec_len)
    out = np.zeros((seq_len, vec_len), dtype=pool.dtype)
    for tok in range(seq_len):
        blk = int(block_table[tok // block_size])
        out[tok] = flat[blk * block_size + tok % block_size]
    return out


def quantize_q8(vec: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Per-32 superblock Q8_0: returns (int8 values, scales per superblock)."""
    x = np.asarray(vec, dtype=np.float64).reshape(-1)
    pad = (-x.size) % Q8_BLOCK
    xp = np.concatenate([x, np.zeros(pad)]) if pad else x
    blocks = xp.reshape(-1, Q8_BLOCK)
    scales = np.max(np.abs(blocks), axis=1) / 127.0
    q = np.where(scales[:, None] > 0,
                 np.clip(np.rint(blocks / np.where(scales == 0, 1.0, scales)[:, None]),
                         -127, 127),
                 0.0).astype(np.int8)
    return q.reshape(-1)[: x.size], scales.astype(np.float32)


def dequantize_q8(q_flat: np.ndarray, scales: np.ndarray, vec_len: int) -> np.ndarray:
    q = np.asarray(q_flat).reshape(-1).astype(np.float64)
    pad = (-q.size) % Q8_BLOCK
    qp = np.concatenate([q, np.zeros(pad)]) if pad else q
    blocks = qp.reshape(-1, Q8_BLOCK)
    out = (blocks * np.asarray(scales, dtype=np.float64)[:, None]).reshape(-1)
    return out[:vec_len].astype(np.float32)


# ---------------------------------------------------------------------------
# GPU cache
# ---------------------------------------------------------------------------

class WgpuPagedKVCache:
    """Paged KV cache executing scatter/gather/quantize on the wgpu bridge."""

    def __init__(self, num_blocks: int, block_size: int, num_kv_heads: int,
                 head_dim: int, driver: WgpuComputeDriver):
        if num_blocks < 1 or block_size < 1 or num_kv_heads < 1 or head_dim < 1:
            raise PagedKvError("cache dimensions must be positive")
        self.num_blocks, self.block_size = int(num_blocks), int(block_size)
        self.num_kv_heads, self.head_dim = int(num_kv_heads), int(head_dim)
        self.vec_len = self.num_kv_heads * self.head_dim
        if self.vec_len > MAX_VEC:
            raise PagedKvError(f"vec_len {self.vec_len} exceeds MAX_VEC={MAX_VEC}")
        self._drv = driver
        self._pool_k = np.zeros((num_blocks, block_size, self.vec_len), np.float32)
        self._pool_v = np.zeros_like(self._pool_k)
        self._qpool_k = np.zeros(self._q_words_total(), np.uint32)
        self._qpool_v = np.zeros_like(self._qpool_k)
        self._scales_k = np.zeros((num_blocks * block_size, self._sb_count()), np.float32)
        self._scales_v = np.zeros_like(self._scales_k)
        self.free_blocks = list(range(num_blocks))
        self.seq_tables: dict[int, list[int]] = {}
        self.seq_lens: dict[int, int] = {}
        self._scatter_pipe = driver.compile_compute(SCATTER_WGSL, entry_point="kv_scatter_f32")
        self._gather_pipe = driver.compile_compute(GATHER_WGSL, entry_point="kv_gather_f32")
        self._quant_pipe = driver.compile_compute(QUANTIZE_WGSL,
                                                  entry_point="kv_quantize_scatter_q8")
        self._dequant_pipe = driver.compile_compute(
            DEQUANTIZE_WGSL, entry_point="kv_dequantize_gather_q8")

    def _sb_count(self) -> int:
        return -(-self.vec_len // Q8_BLOCK)

    def _words_per_token(self) -> int:
        return -(-self.vec_len // 4)

    def _q_words_total(self) -> int:
        return self.num_blocks * self.block_size * self._words_per_token()

    # -- allocation (mirrors atlas.silicon.paged_kv.PagedKVCache) -------------
    def _alloc_slot(self, seq_id: int) -> tuple[int, int]:
        pos = self.seq_lens.get(seq_id, 0)
        table = self.seq_tables.setdefault(seq_id, [])
        if pos % self.block_size == 0:
            if not self.free_blocks:
                raise PagedKvError("PagedKVCache out of free blocks")
            table.append(self.free_blocks.pop(0))
        return table[pos // self.block_size], pos % self.block_size

    # -- GPU ops ----------------------------------------------------------------
    def _dispatch_scatter(self, pool_host: np.ndarray, vec: np.ndarray,
                          block_id: int, slot: int) -> np.ndarray:
        drv = self._drv
        pool_buf = drv.create_storage_buffer(
            np.ascontiguousarray(pool_host.reshape(-1)), read_only=False)
        src_buf = drv.create_storage_buffer(
            np.ascontiguousarray(vec.reshape(-1).astype(np.float32)), read_only=True)
        params = _uniform_u32(block_id, slot, self.block_size, self.vec_len)
        bp = drv.create_uniform_buffer(params)
        drv.dispatch(self._scatter_pipe, [pool_buf, src_buf, bp], (1, 1, 1))
        return drv.read_buffer(pool_buf, np.float32,
                               (self.num_blocks * self.block_size, self.vec_len))

    def _dispatch_gather(self, pool_host: np.ndarray, table: list[int],
                         seq_len: int) -> np.ndarray:
        drv = self._drv
        pool_buf = drv.create_storage_buffer(
            np.ascontiguousarray(pool_host.reshape(-1)), read_only=True)
        bt = drv.create_storage_buffer(
            np.ascontiguousarray(np.asarray(table, dtype=np.uint32)), read_only=True)
        bout = drv.create_empty_storage_buffer(max(4, seq_len * self.vec_len * 4))
        params = _uniform_u32(seq_len, self.block_size, self.vec_len, 0)
        bp = drv.create_uniform_buffer(params)
        drv.dispatch(self._gather_pipe, [pool_buf, bt, bout, bp], (seq_len, 1, 1))
        return drv.read_buffer(bout, np.float32, (seq_len, self.vec_len))

    def _dispatch_quantize(self, vec: np.ndarray, block_id: int, slot: int,
                           qpool: np.ndarray, scales: np.ndarray) -> None:
        drv = self._drv
        src_buf = drv.create_storage_buffer(
            np.ascontiguousarray(vec.reshape(-1).astype(np.float32)), read_only=True)
        q_buf = drv.create_storage_buffer(np.ascontiguousarray(qpool), read_only=False)
        s_buf = drv.create_storage_buffer(
            np.ascontiguousarray(scales.reshape(-1)), read_only=False)
        params = _uniform_u32(block_id, slot, self.block_size, self.vec_len,
                              self._words_per_token(), self._sb_count(), 0, 0)
        bp = drv.create_uniform_buffer(params)
        drv.dispatch(self._quant_pipe, [src_buf, q_buf, s_buf, bp], (1, 1, 1))
        qpool[:] = drv.read_buffer(q_buf, np.uint32, qpool.shape)
        scales[:] = drv.read_buffer(s_buf, np.float32, scales.shape).reshape(scales.shape)

    def _dispatch_dequantize(self, qpool: np.ndarray, scales: np.ndarray,
                             table: list[int], seq_len: int) -> np.ndarray:
        drv = self._drv
        q_buf = drv.create_storage_buffer(np.ascontiguousarray(qpool), read_only=True)
        s_buf = drv.create_storage_buffer(
            np.ascontiguousarray(scales.reshape(-1)), read_only=True)
        bt = drv.create_storage_buffer(
            np.ascontiguousarray(np.asarray(table, dtype=np.uint32)), read_only=True)
        bout = drv.create_empty_storage_buffer(max(4, seq_len * self.vec_len * 4))
        params = _uniform_u32(seq_len, self.block_size, self.vec_len,
                              self._words_per_token(), self._sb_count(), 0, 0, 0)
        bp = drv.create_uniform_buffer(params)
        drv.dispatch(self._dequant_pipe, [q_buf, s_buf, bt, bout, bp], (seq_len, 1, 1))
        return drv.read_buffer(bout, np.float32, (seq_len, self.vec_len))

    # -- public API (mirrors PagedKVCache) ---------------------------------------
    def append_token(self, seq_id: int, k_vec: np.ndarray, v_vec: np.ndarray) -> None:
        blk, slot = self._alloc_slot(seq_id)
        k_vec = np.asarray(k_vec, dtype=np.float32).reshape(-1)
        v_vec = np.asarray(v_vec, dtype=np.float32).reshape(-1)
        if k_vec.size != self.vec_len or v_vec.size != self.vec_len:
            raise PagedKvError(f"token vectors must have length {self.vec_len}")
        self._pool_k = self._dispatch_scatter(self._pool_k, k_vec, blk, slot)
        self._pool_v = self._dispatch_scatter(self._pool_v, v_vec, blk, slot)
        self.seq_lens[seq_id] = self.seq_lens.get(seq_id, 0) + 1

    def append_token_q8(self, seq_id: int, k_vec: np.ndarray,
                        v_vec: np.ndarray) -> None:
        blk, slot = self._alloc_slot(seq_id)
        self._dispatch_quantize(np.asarray(k_vec, np.float32), blk, slot,
                                self._qpool_k, self._scales_k)
        self._dispatch_quantize(np.asarray(v_vec, np.float32), blk, slot,
                                self._qpool_v, self._scales_v)
        self.seq_lens[seq_id] = self.seq_lens.get(seq_id, 0) + 1

    def gather(self, seq_id: int) -> tuple[np.ndarray, np.ndarray]:
        seq_len = self.seq_lens.get(seq_id, 0)
        table = self.seq_tables.get(seq_id, [])
        if seq_len == 0:
            return (np.zeros((0, self.vec_len), np.float32),
                    np.zeros((0, self.vec_len), np.float32))
        return (self._dispatch_gather(self._pool_k, table, seq_len),
                self._dispatch_gather(self._pool_v, table, seq_len))

    def gather_q8(self, seq_id: int) -> tuple[np.ndarray, np.ndarray]:
        seq_len = self.seq_lens.get(seq_id, 0)
        table = self.seq_tables.get(seq_id, [])
        if seq_len == 0:
            return (np.zeros((0, self.vec_len), np.float32),
                    np.zeros((0, self.vec_len), np.float32))
        return (self._dispatch_dequantize(self._qpool_k, self._scales_k, table, seq_len),
                self._dispatch_dequantize(self._qpool_v, self._scales_v, table, seq_len))

    def block_table(self, seq_id: int) -> list[int]:
        return list(self.seq_tables.get(seq_id, []))


__all__ = [
    "PagedKvError", "Q8_BLOCK", "MAX_VEC", "SCATTER_WGSL", "GATHER_WGSL",
    "QUANTIZE_WGSL", "DEQUANTIZE_WGSL", "cpu_scatter", "cpu_gather",
    "quantize_q8", "dequantize_q8", "WgpuPagedKVCache",
]
