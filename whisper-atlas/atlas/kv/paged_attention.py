"""ATLAS-407: paged attention kernel (gather-from-blocks + SDPA).

Computes exact causal GQA attention over non-contiguous paged KV blocks:
tokens are gathered from physical blocks in logical order via the block
table, KV heads are repeat-interleaved to the query head count, and
scaled-dot-product attention runs with an explicit position mask — so
results match a contiguous KV cache to float rounding (< 1e-5) on both
CPU and CUDA.

Block tables are plain ``list[int]`` physical block ids (as produced by
``atlas.kv.paged_allocator.PagedAllocator``); this module owns the tensors.
``PagedKVPool`` holds one ``(K, V)`` tensor pair per physical block of
shape ``(1, n_kv_heads, block_size, head_dim)``. Prefill (``q_len ==
seq_len``), chunked prefill (query starts at ``q_offset``), and single-token
decode (``q_len == 1`` at the end) are all supported by one mask rule:
key position ``j`` is visible to query position ``p`` iff ``j <= p``.
"""
from __future__ import annotations

from typing import Iterable

import torch
import torch.nn.functional as F


class PagedKVPool:
    """Physical KV blocks keyed by block id, plus logical-order gathering."""

    def __init__(self, *, n_kv_heads: int, head_dim: int, block_size: int,
                 device: str = "cpu", dtype: torch.dtype = torch.float32):
        if min(n_kv_heads, head_dim, block_size) <= 0:
            raise ValueError("n_kv_heads/head_dim/block_size must be positive")
        self.n_kv_heads, self.head_dim, self.block_size = n_kv_heads, head_dim, block_size
        self.device = torch.device(device)
        self.dtype = dtype
        self._k: dict[int, torch.Tensor] = {}
        self._v: dict[int, torch.Tensor] = {}

    def allocate_block(self, block_id: int) -> None:
        if block_id in self._k:
            raise ValueError(f"block {block_id} already allocated")
        shape = (1, self.n_kv_heads, self.block_size, self.head_dim)
        self._k[block_id] = torch.empty(shape, device=self.device, dtype=self.dtype)
        self._v[block_id] = torch.empty(shape, device=self.device, dtype=self.dtype)

    def ensure_blocks(self, block_table: Iterable[int]) -> None:
        for bid in block_table:
            if bid not in self._k:
                self.allocate_block(int(bid))

    def write_token(self, block_table: list[int], position: int,
                    k: torch.Tensor, v: torch.Tensor) -> None:
        """Write one position's K/V: shapes (1, n_kv_heads, 1, head_dim)."""
        if position < 0:
            raise ValueError("position must be >= 0")
        block_idx, offset = divmod(position, self.block_size)
        if block_idx >= len(block_table):
            raise IndexError(f"position {position} beyond block table ({len(block_table)} blocks)")
        bid = block_table[block_idx]
        if bid not in self._k:
            self.allocate_block(bid)
        for name, incoming, buf in (("k", k, self._k[bid]), ("v", v, self._v[bid])):
            if tuple(incoming.shape) != (1, self.n_kv_heads, 1, self.head_dim):
                raise ValueError(f"{name} shape {tuple(incoming.shape)} != "
                                 f"(1,{self.n_kv_heads},1,{self.head_dim})")
            buf[:, :, offset:offset + 1, :] = incoming.to(device=buf.device, dtype=buf.dtype)

    def store_contiguous(self, block_table: list[int], K: torch.Tensor, V: torch.Tensor) -> None:
        """Scatter a contiguous (1, n_kv, seq, hd) K/V into paged blocks."""
        if K.shape[:2] != (1, self.n_kv_heads) or V.shape != K.shape:
            raise ValueError(f"K/V shapes must both be (1,{self.n_kv_heads},seq,{self.head_dim})")
        seq_len = K.shape[2]
        needed = (seq_len + self.block_size - 1) // self.block_size
        if len(block_table) < needed:
            raise ValueError(f"block table too short: {len(block_table)} < {needed} blocks")
        for pos in range(seq_len):
            self.write_token(block_table, pos, K[:, :, pos:pos + 1, :], V[:, :, pos:pos + 1, :])

    def gather(self, block_table: list[int], seq_len: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Gather logical-order contiguous K/V (1, n_kv_heads, seq_len, head_dim)."""
        if seq_len < 0:
            raise ValueError("seq_len must be >= 0")
        needed = (seq_len + self.block_size - 1) // self.block_size if seq_len else 0
        if len(block_table) < needed:
            raise ValueError(f"block table too short for seq_len={seq_len}: "
                             f"{len(block_table)} < {needed} blocks")
        ks, vs = [], []
        for idx in range(needed):
            bid = block_table[idx]
            if bid not in self._k:
                raise KeyError(f"block {bid} not allocated in pool")
            take = min(self.block_size, seq_len - idx * self.block_size)
            ks.append(self._k[bid][:, :, :take, :])
            vs.append(self._v[bid][:, :, :take, :])
        if not ks:
            empty = torch.empty((1, self.n_kv_heads, 0, self.head_dim),
                                device=self.device, dtype=self.dtype)
            return empty, empty.clone()
        return torch.cat(ks, dim=2), torch.cat(vs, dim=2)

    def block_bytes(self, block_id: int) -> int:
        return int(self._k[block_id].numel() * self._k[block_id].element_size()
                   + self._v[block_id].numel() * self._v[block_id].element_size())


def paged_attention(q: torch.Tensor, pool: PagedKVPool, block_table: list[int],
                    seq_len: int, *, q_offset: int = 0) -> torch.Tensor:
    """Exact causal GQA attention of ``q`` over paged K/V.

    ``q``: (1, n_heads, q_len, head_dim) on any device (K/V are gathered to
    q's device/dtype for the math). Query positions are
    ``q_offset .. q_offset+q_len-1``; key ``j`` is visible iff ``j <= p``.
    Returns (1, n_heads, q_len, head_dim).
    """
    if q.ndim != 4 or q.shape[0] != 1:
        raise ValueError(f"q must be (1, n_heads, q_len, head_dim), got {tuple(q.shape)}")
    _, n_heads, q_len, head_dim = q.shape
    if head_dim != pool.head_dim:
        raise ValueError(f"head_dim {head_dim} != pool head_dim {pool.head_dim}")
    if n_heads % pool.n_kv_heads:
        raise ValueError(f"n_heads {n_heads} not divisible by n_kv_heads {pool.n_kv_heads}")
    if seq_len < 1 or q_len < 1 or q_offset < 0 or q_offset + q_len > seq_len:
        raise ValueError(f"bad lengths: seq_len={seq_len} q_len={q_len} q_offset={q_offset} "
                         "(queries must lie within stored KV)")
    K, V = pool.gather(list(block_table), seq_len)
    K = K.to(device=q.device, dtype=q.dtype)
    V = V.to(device=q.device, dtype=q.dtype)
    n_rep = n_heads // pool.n_kv_heads
    if n_rep > 1:
        K = K.repeat_interleave(n_rep, dim=1)
        V = V.repeat_interleave(n_rep, dim=1)
    q_pos = torch.arange(q_offset, q_offset + q_len, device=q.device).view(q_len, 1)
    k_pos = torch.arange(seq_len, device=q.device).view(1, seq_len)
    mask = k_pos <= q_pos  # (q_len, seq_len) bool: visible iff key<=query position
    return F.scaled_dot_product_attention(q, K, V, attn_mask=mask, is_causal=False)
