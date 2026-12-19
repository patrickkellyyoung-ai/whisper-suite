"""Whisper ATLAS v2.0 Pure Silicon — Paged KV Cache Manager & Block-Table Scatter/Gather Kernel.

Manages fixed-size KV blocks on GPU and scatters/gathers token KV vectors via NVRTC CUDA kernels.
"""
from __future__ import annotations

import ctypes
from contextlib import nullcontext
import torch

from atlas.silicon.nvrtc_driver import get_driver

PAGED_KV_CU_SRC = r"""
extern "C" __global__ void kv_scatter_f32(
    float* __restrict__ kv_pool,
    const float* __restrict__ src,
    int block_id,
    int slot_in_block,
    int block_size,
    int num_kv_heads,
    int head_dim
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int vec_len = num_kv_heads * head_dim;
    if (idx >= vec_len) return;
    unsigned long long dst_offset = (((unsigned long long)block_id * block_size) + slot_in_block) * vec_len + idx;
    kv_pool[dst_offset] = src[idx];
}

extern "C" __global__ void kv_gather_f32(
    const float* __restrict__ kv_pool,
    const int* __restrict__ block_table,
    float* __restrict__ out,
    int seq_len,
    int block_size,
    int num_kv_heads,
    int head_dim
) {
    int vec_len = num_kv_heads * head_dim;
    unsigned long long index = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= (unsigned long long)seq_len * vec_len) return;
    int tok = index / vec_len;
    int idx = index % vec_len;
    int blk = block_table[tok / block_size];
    int slot = tok % block_size;
    unsigned long long src_offset = (((unsigned long long)blk * block_size) + slot) * vec_len + idx;
    out[index] = kv_pool[src_offset];
}
"""


class PagedKVCache:
    """Paged KV cache with transactional host metadata and stream-fenced CUDA.

    Host calls must be serialized by the owner. GPU work may use different
    caller streams; events order pool reads/writes. No silent CPU fallback.
    """

    def __init__(
        self,
        num_blocks: int,
        block_size: int,
        num_kv_heads: int,
        head_dim: int,
        device: str | torch.device = "cuda:0",
    ) -> None:
        dimensions = (num_blocks, block_size, num_kv_heads, head_dim)
        if any(type(value) is not int or not 1 <= value <= 2**31 - 1 for value in dimensions):
            raise ValueError("cache dimensions must be positive int32 integers")
        if num_kv_heads * head_dim > 2**31 - 1:
            raise ValueError("KV vector length exceeds INT_MAX")
        self.num_blocks = num_blocks
        self.block_size = block_size
        self.num_kv_heads = num_kv_heads
        self.head_dim = head_dim
        self.device = torch.device(device)
        if self.device.type not in ("cpu", "cuda"):
            raise ValueError("cache device must be CPU or CUDA")
        if self.device.type == "cuda" and self.device.index is None:
            self.device = torch.device("cuda", torch.cuda.current_device())
        self.k_pool = torch.zeros((num_blocks, block_size, num_kv_heads, head_dim), device=self.device, dtype=torch.float32)
        self.v_pool = torch.zeros((num_blocks, block_size, num_kv_heads, head_dim), device=self.device, dtype=torch.float32)
        self.free_blocks = list(range(num_blocks))
        self.seq_tables: dict[int, list[int]] = {}
        self.seq_lens: dict[int, int] = {}
        self._tail = None
        if self.device.type == "cuda":
            with torch.cuda.device(self.device):
                self._tail = torch.cuda.current_stream(self.device).record_event()

    def append_token(self, seq_id: int, k_vec: torch.Tensor, v_vec: torch.Tensor) -> None:
        if type(seq_id) is not int or seq_id < 0:
            raise ValueError("seq_id must be a nonnegative integer")
        for vector in (k_vec, v_vec):
            if (not isinstance(vector, torch.Tensor) or vector.shape != (self.num_kv_heads, self.head_dim)
                    or not vector.is_floating_point() or vector.requires_grad):
                raise ValueError("K/V must be inference-only floating tensors matching KV geometry")
        pos = self.seq_lens.get(seq_id, 0)
        if pos >= 2**31 - 1:
            raise ValueError("sequence length exceeds INT_MAX")
        table = self.seq_tables.get(seq_id, [])
        new_block = pos % self.block_size == 0
        if new_block:
            if not self.free_blocks:
                raise RuntimeError("PagedKVCache out of free blocks")
            blk_id = self.free_blocks[0]
        else:
            blk_id = table[pos // self.block_size]
        slot = pos % self.block_size
        with torch.cuda.device(self.device) if self.device.type == "cuda" else nullcontext():
            k_c = k_vec.to(self.device, dtype=torch.float32).contiguous()
            v_c = v_vec.to(self.device, dtype=torch.float32).contiguous()
            if self.device.type == "cuda":
                stream = torch.cuda.current_stream(self.device)
                stream.wait_event(self._tail)
                drv = get_driver()
                fn = drv.get_function(PAGED_KV_CU_SRC, "kv_scatter_f32", device_idx=self.device.index)
                blocks = (self.num_kv_heads * self.head_dim + 127) // 128
                for pool, vec in ((self.k_pool, k_c), (self.v_pool, v_c)):
                    drv.launch(fn, (blocks, 1, 1), (128, 1, 1),
                               [pool, vec, ctypes.c_int(blk_id), ctypes.c_int(slot),
                                ctypes.c_int(self.block_size), ctypes.c_int(self.num_kv_heads),
                                ctypes.c_int(self.head_dim)], stream_ptr=stream.cuda_stream)
                    pool.record_stream(stream)
                    vec.record_stream(stream)
                self._tail = stream.record_event()
            else:
                self.k_pool[blk_id, slot].copy_(k_c)
                self.v_pool[blk_id, slot].copy_(v_c)
        if new_block:
            self.free_blocks.pop(0)
            table = [*table, blk_id]
        self.seq_tables[seq_id] = table
        self.seq_lens[seq_id] = pos + 1

    def gather(self, seq_id: int) -> tuple[torch.Tensor, torch.Tensor]:
        if type(seq_id) is not int or seq_id < 0:
            raise ValueError("seq_id must be a nonnegative integer")
        seq_len = self.seq_lens.get(seq_id, 0)
        table = self.seq_tables.get(seq_id, [])
        out_k = torch.empty((seq_len, self.num_kv_heads, self.head_dim), device=self.device, dtype=torch.float32)
        out_v = torch.empty((seq_len, self.num_kv_heads, self.head_dim), device=self.device, dtype=torch.float32)
        if seq_len == 0:
            return out_k, out_v

        if self.device.type == "cuda":
            with torch.cuda.device(self.device):
                stream = torch.cuda.current_stream(self.device)
                stream.wait_event(self._tail)
                bt = torch.tensor(table, device=self.device, dtype=torch.int32)
                drv = get_driver()
                fn = drv.get_function(PAGED_KV_CU_SRC, "kv_gather_f32", device_idx=self.device.index)
                blocks = (seq_len * self.num_kv_heads * self.head_dim + 127) // 128
                for pool, out in ((self.k_pool, out_k), (self.v_pool, out_v)):
                    drv.launch(fn, (blocks, 1, 1), (128, 1, 1),
                               [pool, bt, out, ctypes.c_int(seq_len), ctypes.c_int(self.block_size),
                                ctypes.c_int(self.num_kv_heads), ctypes.c_int(self.head_dim)],
                               stream_ptr=stream.cuda_stream)
                    pool.record_stream(stream)
                bt.record_stream(stream)
                self._tail = stream.record_event()
        else:
            for t in range(seq_len):
                blk = table[t // self.block_size]
                slot = t % self.block_size
                out_k[t].copy_(self.k_pool[blk, slot])
                out_v[t].copy_(self.v_pool[blk, slot])
        return out_k, out_v
