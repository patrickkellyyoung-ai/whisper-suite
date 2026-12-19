"""GPU-resident paged KV cache allocator, FP16 and Q8_0 (ATLAS3-053-R2).

K and V for every sequence live in fixed-size pages on the CUDA device. A page
holds ``block_size`` token positions for all KV heads. Sequences map to lists of
page ids through a block table, so memory is allocated as sequences grow and
returned to a free pool when they end, with no reallocation or fragmentation.

Storage per page:
  dtype "fp16": K and V as float16 tensors [block_size, kv_heads, head_dim].
  dtype "q8_0": K and V as int8 codes plus float16 scales, one scale per 32 values
                along head_dim (ggml Q8_0 grouping). head_dim must be a multiple of 32.
                Values are quantised when written and dequantised when gathered.

Host-side bookkeeping (block table, free list, lengths) is plain Python. The data
itself never leaves the device except through ``gather``.

Errors: ``OutOfBlocks`` is raised before any state changes, so a failed append
leaves the cache exactly as it was.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import Dict, List, Tuple

import torch

Q8_GROUP = 32
DTYPES = ("fp16", "q8_0")


class KVCacheError(ValueError):
    """Raised for invalid configuration or unknown sequences."""


class OutOfBlocks(RuntimeError):
    """Raised when an append needs more pages than are free."""


@dataclass
class _Seq:
    blocks: List[int] = field(default_factory=list)
    length: int = 0


class PagedKVCache:
    def __init__(
        self,
        num_blocks: int,
        block_size: int,
        kv_heads: int,
        head_dim: int,
        dtype: str = "fp16",
        device: str = "cuda",
    ) -> None:
        if dtype not in DTYPES:
            raise KVCacheError(f"dtype must be one of {DTYPES}")
        for name, v in (("num_blocks", num_blocks), ("block_size", block_size),
                        ("kv_heads", kv_heads), ("head_dim", head_dim)):
            if not isinstance(v, int) or isinstance(v, bool) or v <= 0:
                raise KVCacheError(f"{name} must be a positive integer")
        if dtype == "q8_0" and head_dim % Q8_GROUP:
            raise KVCacheError(f"q8_0 needs head_dim divisible by {Q8_GROUP}")
        if device.startswith("cuda") and not torch.cuda.is_available():
            raise KVCacheError("CUDA requested but not available")

        self.num_blocks = num_blocks
        self.block_size = block_size
        self.kv_heads = kv_heads
        self.head_dim = head_dim
        self.dtype = dtype
        self.device = torch.device(device)
        shape = (num_blocks, block_size, kv_heads, head_dim)
        if dtype == "fp16":
            self.k = torch.zeros(shape, dtype=torch.float16, device=self.device)
            self.v = torch.zeros(shape, dtype=torch.float16, device=self.device)
        else:
            scale_shape = (num_blocks, block_size, kv_heads, head_dim // Q8_GROUP)
            self.k = torch.zeros(shape, dtype=torch.int8, device=self.device)
            self.v = torch.zeros(shape, dtype=torch.int8, device=self.device)
            self.k_scale = torch.zeros(scale_shape, dtype=torch.float16, device=self.device)
            self.v_scale = torch.zeros(scale_shape, dtype=torch.float16, device=self.device)
        self._free: deque = deque(range(num_blocks))
        self._seqs: Dict[str, _Seq] = {}

    # ----- bookkeeping -------------------------------------------------------------------
    @property
    def free_blocks(self) -> int:
        return len(self._free)

    @property
    def used_blocks(self) -> int:
        return self.num_blocks - len(self._free)

    def bytes_per_token(self) -> float:
        elems = self.kv_heads * self.head_dim * 2  # K and V
        if self.dtype == "fp16":
            return elems * 2.0
        return elems * (1.0 + 2.0 / Q8_GROUP)  # int8 codes + fp16 scale per 32

    def length(self, seq_id: str) -> int:
        return self._require(seq_id).length

    def block_table(self, seq_id: str) -> Tuple[int, ...]:
        return tuple(self._require(seq_id).blocks)

    def _require(self, seq_id: str) -> _Seq:
        if seq_id not in self._seqs:
            raise KVCacheError(f"unknown sequence {seq_id!r}")
        return self._seqs[seq_id]

    def create(self, seq_id: str) -> None:
        if not isinstance(seq_id, str) or not seq_id:
            raise KVCacheError("seq_id must be a non-empty string")
        if seq_id in self._seqs:
            raise KVCacheError(f"sequence {seq_id!r} already exists")
        self._seqs[seq_id] = _Seq()

    def free(self, seq_id: str) -> int:
        seq = self._require(seq_id)
        for block in reversed(seq.blocks):
            self._free.append(block)
        returned = len(seq.blocks)
        del self._seqs[seq_id]
        return returned

    # ----- data path ---------------------------------------------------------------------
    def append(self, seq_id: str, k_new: torch.Tensor, v_new: torch.Tensor) -> None:
        """Append T tokens. k_new and v_new have shape [T, kv_heads, head_dim]."""
        seq = self._require(seq_id)
        expect = (k_new.shape[0], self.kv_heads, self.head_dim)
        if k_new.dim() != 3 or tuple(k_new.shape) != expect or tuple(v_new.shape) != expect:
            raise KVCacheError(f"k/v must be [T, {self.kv_heads}, {self.head_dim}]")
        t_count = int(k_new.shape[0])
        if t_count == 0:
            return

        # Plan every page before touching state, so OutOfBlocks leaves the cache unchanged.
        needed_pages = -(-(seq.length + t_count) // self.block_size) - len(seq.blocks)
        if needed_pages > len(self._free):
            raise OutOfBlocks(f"need {needed_pages} pages, only {len(self._free)} free")
        new_pages = [self._free[i] for i in range(needed_pages)]
        for _ in range(needed_pages):
            self._free.popleft()
        seq.blocks.extend(new_pages)

        k_dev = k_new.to(self.device, dtype=torch.float32)
        v_dev = v_new.to(self.device, dtype=torch.float32)
        for t in range(t_count):
            pos = seq.length + t
            block = seq.blocks[pos // self.block_size]
            off = pos % self.block_size
            self._write_token(block, off, k_dev[t], v_dev[t])
        seq.length += t_count

    def _write_token(self, block: int, off: int, k_tok: torch.Tensor, v_tok: torch.Tensor) -> None:
        if self.dtype == "fp16":
            self.k[block, off] = k_tok.to(torch.float16)
            self.v[block, off] = v_tok.to(torch.float16)
            return
        kq, ks = _quantize(k_tok)
        vq, vs = _quantize(v_tok)
        self.k[block, off] = kq
        self.k_scale[block, off] = ks
        self.v[block, off] = vq
        self.v_scale[block, off] = vs

    def gather(self, seq_id: str) -> Tuple[torch.Tensor, torch.Tensor]:
        """Return K and V for the whole sequence as float32 [L, kv_heads, head_dim]."""
        seq = self._require(seq_id)
        if seq.length == 0:
            empty = torch.zeros((0, self.kv_heads, self.head_dim), dtype=torch.float32, device=self.device)
            return empty, empty.clone()
        idx = torch.tensor(seq.blocks, dtype=torch.long, device=self.device)
        k = self.k[idx].reshape(-1, self.kv_heads, self.head_dim)[: seq.length]
        v = self.v[idx].reshape(-1, self.kv_heads, self.head_dim)[: seq.length]
        if self.dtype == "fp16":
            return k.to(torch.float32), v.to(torch.float32)
        ks = self.k_scale[idx].reshape(-1, self.kv_heads, self.head_dim // Q8_GROUP)[: seq.length]
        vs = self.v_scale[idx].reshape(-1, self.kv_heads, self.head_dim // Q8_GROUP)[: seq.length]
        return _dequantize(k, ks), _dequantize(v, vs)


def _quantize(x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """x: [kv_heads, head_dim] float32 -> int8 codes and fp16 scales per 32 values."""
    groups = x.reshape(x.shape[0], -1, Q8_GROUP)
    amax = groups.abs().amax(dim=-1)
    scale16 = (amax / 127.0).to(torch.float16)
    scale = scale16.to(torch.float32).unsqueeze(-1)
    safe = torch.where(scale > 0, scale, torch.ones_like(scale))
    q = torch.round(groups / safe).clamp(-127, 127).to(torch.int8)
    q = torch.where(scale > 0, q, torch.zeros_like(q))
    return q.reshape(x.shape), scale16


def _dequantize(codes: torch.Tensor, scales: torch.Tensor) -> torch.Tensor:
    """codes [L, kv, D] int8 with scales [L, kv, D/32] fp16 -> float32 [L, kv, D]."""
    L, kv, d = codes.shape
    groups = codes.to(torch.float32).reshape(L, kv, d // Q8_GROUP, Q8_GROUP)
    out = groups * scales.to(torch.float32).unsqueeze(-1)
    return out.reshape(L, kv, d)


def main() -> int:
    cache = PagedKVCache(num_blocks=8, block_size=4, kv_heads=2, head_dim=32, dtype="q8_0")
    cache.create("s")
    k = torch.randn(6, 2, 32)
    v = torch.randn(6, 2, 32)
    cache.append("s", k, v)
    kk, vv = cache.gather("s")
    assert kk.shape == (6, 2, 32)
    assert float((kk.cpu() - k).abs().max()) < 0.1
    assert cache.used_blocks == 2
    cache.free("s")
    assert cache.free_blocks == 8
    print("paged_kv_gpu self-check OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
