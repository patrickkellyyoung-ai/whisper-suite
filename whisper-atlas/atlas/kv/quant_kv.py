"""ATLAS-408: quantized KV cache (FP8 / Q8_0 KV compression).

Stores paged K/V in int8 (Q8_0-style per-token, per-head scales) or FP8
e4m3 (per-token, per-head scales) instead of FP32, cutting KV VRAM by
>2x (3.5x at head_dim=32) for long contexts. Dequantization on gather is
exact inverse scaling, so the pool is a drop-in for
``atlas.kv.paged_attention.PagedKVPool``: its ``gather()`` returns float
K/V and ``paged_attention()`` runs unchanged over it.

Scales are per (head, token): ``scale = absmax(values over head_dim)/127``
for int8 (signed symmetric, zero-point-free) and ``absmax/448`` for FP8
e4m3 (max finite 448). A zero slice stores scale 1.0 and all-zero codes.
Bytes accounting is exact: stored int8/fp8 codes (1 B/elem) + float32
scales per (head, token) for K and V separately, vs 4 B/elem FP32.
"""
from __future__ import annotations

import torch

MODES = ("int8", "fp8", "fp32")


def _quantize_slice(x: torch.Tensor, mode: str):
    """Quantize (1, heads, 1, hd) -> (codes, scale (1, heads, 1, 1))."""
    if mode == "fp32":
        return x.float(), torch.ones(x.shape[:3] + (1,), device=x.device, dtype=torch.float32)
    absmax = x.float().abs().amax(dim=-1, keepdim=True)
    if mode == "int8":
        scale = torch.where(absmax > 0, absmax / 127.0, torch.ones_like(absmax))
        q = torch.round(x.float() / scale).clamp(-127, 127).to(torch.int8)
        return q, scale
    if mode == "fp8":
        scale = torch.where(absmax > 0, absmax / 448.0, torch.ones_like(absmax))
        q = (x.float() / scale).to(torch.float8_e4m3fn)
        return q, scale
    raise ValueError(f"unknown quant mode {mode!r}; expected one of {MODES}")


def _dequantize_slice(q: torch.Tensor, scale: torch.Tensor, mode: str) -> torch.Tensor:
    if mode == "fp32":
        return q.float()
    return q.float() * scale.float()


class QuantizedKVPool:
    """Paged KV cache storing quantized blocks; gather() dequantizes."""

    def __init__(self, *, n_kv_heads: int, head_dim: int, block_size: int,
                 mode: str = "int8", device: str = "cpu"):
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}, got {mode!r}")
        if min(n_kv_heads, head_dim, block_size) <= 0:
            raise ValueError("n_kv_heads/head_dim/block_size must be positive")
        self.n_kv_heads, self.head_dim, self.block_size = n_kv_heads, head_dim, block_size
        self.mode = mode
        self.device = torch.device(device)
        self._k: dict[int, torch.Tensor] = {}
        self._v: dict[int, torch.Tensor] = {}
        self._ks: dict[int, torch.Tensor] = {}
        self._vs: dict[int, torch.Tensor] = {}

    # -- storage -------------------------------------------------------------
    def _code_dtype(self):
        return {"int8": torch.int8, "fp8": torch.float8_e4m3fn, "fp32": torch.float32}[self.mode]

    def allocate_block(self, block_id: int) -> None:
        if block_id in self._k:
            raise ValueError(f"block {block_id} already allocated")
        shape = (1, self.n_kv_heads, self.block_size, self.head_dim)
        sshape = (1, self.n_kv_heads, self.block_size, 1)
        self._k[block_id] = torch.empty(shape, device=self.device, dtype=self._code_dtype())
        self._v[block_id] = torch.empty(shape, device=self.device, dtype=self._code_dtype())
        self._ks[block_id] = torch.empty(sshape, device=self.device, dtype=torch.float32)
        self._vs[block_id] = torch.empty(sshape, device=self.device, dtype=torch.float32)

    def ensure_blocks(self, block_table) -> None:
        for bid in block_table:
            if int(bid) not in self._k:
                self.allocate_block(int(bid))

    def write_token(self, block_table: list[int], position: int,
                    k: torch.Tensor, v: torch.Tensor) -> None:
        if position < 0:
            raise ValueError("position must be >= 0")
        block_idx, offset = divmod(position, self.block_size)
        if block_idx >= len(block_table):
            raise IndexError(f"position {position} beyond block table ({len(block_table)} blocks)")
        bid = block_table[block_idx]
        if bid not in self._k:
            self.allocate_block(bid)
        for incoming, codes, scales in ((k, self._k[bid], self._ks[bid]),
                                        (v, self._v[bid], self._vs[bid])):
            if tuple(incoming.shape) != (1, self.n_kv_heads, 1, self.head_dim):
                raise ValueError(f"token shape {tuple(incoming.shape)} != "
                                 f"(1,{self.n_kv_heads},1,{self.head_dim})")
            q, s = _quantize_slice(incoming, self.mode)
            codes[:, :, offset:offset + 1, :] = q.to(codes.dtype)
            scales[:, :, offset:offset + 1, :] = s

    def store_contiguous(self, block_table: list[int], K: torch.Tensor, V: torch.Tensor) -> None:
        if K.shape[:2] != (1, self.n_kv_heads) or V.shape != K.shape:
            raise ValueError(f"K/V shapes must both be (1,{self.n_kv_heads},seq,{self.head_dim})")
        seq_len = K.shape[2]
        needed = (seq_len + self.block_size - 1) // self.block_size
        if len(block_table) < needed:
            raise ValueError(f"block table too short: {len(block_table)} < {needed} blocks")
        for pos in range(seq_len):
            self.write_token(block_table, pos, K[:, :, pos:pos + 1, :], V[:, :, pos:pos + 1, :])

    # -- gather / accounting -----------------------------------------------------
    def gather(self, block_table: list[int], seq_len: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Dequantized contiguous K/V (1, n_kv_heads, seq_len, head_dim) float32."""
        needed = (seq_len + self.block_size - 1) // self.block_size if seq_len else 0
        if len(block_table) < needed:
            raise ValueError(f"block table too short for seq_len={seq_len}")
        ks, vs = [], []
        for idx in range(needed):
            bid = block_table[idx]
            if bid not in self._k:
                raise KeyError(f"block {bid} not allocated in pool")
            take = min(self.block_size, seq_len - idx * self.block_size)
            ks.append(_dequantize_slice(self._k[bid][:, :, :take, :],
                                        self._ks[bid][:, :, :take, :], self.mode))
            vs.append(_dequantize_slice(self._v[bid][:, :, :take, :],
                                        self._vs[bid][:, :, :take, :], self.mode))
        if not ks:
            empty = torch.empty((1, self.n_kv_heads, 0, self.head_dim),
                                device=self.device, dtype=torch.float32)
            return empty, empty.clone()
        return torch.cat(ks, dim=2), torch.cat(vs, dim=2)

    def stored_bytes(self, seq_len: int) -> int:
        """Exact stored bytes for ``seq_len`` tokens (codes + fp32 scales, K and V)."""
        if self.mode == "fp32":
            return seq_len * self.n_kv_heads * self.head_dim * 4 * 2
        per_token = 2 * (self.n_kv_heads * self.head_dim * 1 + self.n_kv_heads * 4)
        return seq_len * per_token

    def fp32_bytes(self, seq_len: int) -> int:
        return seq_len * self.n_kv_heads * self.head_dim * 4 * 2

    def compression_ratio(self, seq_len: int) -> float:
        return self.fp32_bytes(seq_len) / max(1, self.stored_bytes(seq_len))
