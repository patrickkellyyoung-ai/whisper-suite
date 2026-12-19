"""Whisper ATLAS v2.0 Pure Silicon — Q8_0 Quantized KV Cache.

Compresses KV cache tensors to Q8_0 (int8 + fp16 scale per 32-element block)
for ~2x longer context on 6 GB GPUs.
"""
from __future__ import annotations

from contextlib import nullcontext

import torch

from atlas.silicon.kernels.q8_0_cu import dequantize_q8_0, Q8_0_BLOCK_SIZE, Q8_0_BYTES_PER_BLOCK


class QuantizedKVCacheQ8:
    """Paired per-token Q8_0 blocks. Host calls must be serialized by the owner."""

    def __init__(self, num_kv_heads: int, head_dim: int, device: str | torch.device = "cuda:0") -> None:
        if any(type(value) is not int or value <= 0 for value in (num_kv_heads, head_dim)):
            raise ValueError("KV dimensions must be positive integers")
        if (num_kv_heads * head_dim) % Q8_0_BLOCK_SIZE != 0:
            raise ValueError("num_kv_heads * head_dim must be a multiple of 32")
        self.num_kv_heads = num_kv_heads
        self.head_dim = head_dim
        self.device = torch.device(device)
        if self.device.type not in ("cpu", "cuda"):
            raise ValueError("cache device must be CPU or CUDA")
        if self.device.type == "cuda" and self.device.index is None:
            self.device = torch.device("cuda", torch.cuda.current_device())
        self.k_blocks: list[torch.Tensor] = []
        self.v_blocks: list[torch.Tensor] = []
        self._tail = None

    @staticmethod
    def _quantize_q8_0(t: torch.Tensor) -> torch.Tensor:
        xb = t.contiguous().view(-1, Q8_0_BLOCK_SIZE).to(torch.float32)
        if not torch.isfinite(xb).all().item():
            raise ValueError("Q8 cache inputs must be finite float32 values")
        amax = xb.abs().amax(dim=1, keepdim=True)
        d = (amax / 127.0).to(torch.float16)
        if not torch.isfinite(d).all().item():
            raise ValueError("Q8 cache scale exceeds finite float16 range")
        divisor = torch.where(d == 0, torch.ones_like(d), d).to(torch.float32)
        qs = torch.round(xb / divisor).clamp(-127, 127).to(torch.int8)
        return torch.cat([d.view(torch.uint8).view(-1, 2), qs.view(torch.uint8)], dim=1).contiguous()

    def append(self, k: torch.Tensor, v: torch.Tensor) -> None:
        for vector in (k, v):
            if (not isinstance(vector, torch.Tensor) or vector.shape != (self.num_kv_heads, self.head_dim)
                    or not vector.is_floating_point() or vector.requires_grad):
                raise ValueError("K/V must be inference-only floating tensors matching KV geometry")
        with torch.cuda.device(self.device) if self.device.type == "cuda" else nullcontext():
            if self.device.type == "cuda":
                stream = torch.cuda.current_stream(self.device)
                if self._tail is not None:
                    stream.wait_event(self._tail)
            packed_k = self._quantize_q8_0(k.to(self.device, dtype=torch.float32))
            packed_v = self._quantize_q8_0(v.to(self.device, dtype=torch.float32))
            if self.device.type == "cuda":
                self._tail = stream.record_event()
        self.k_blocks.append(packed_k)
        self.v_blocks.append(packed_v)

    def gather(self) -> tuple[torch.Tensor, torch.Tensor]:
        seq_len = len(self.k_blocks)
        if seq_len == 0:
            empty = torch.empty((0, self.num_kv_heads, self.head_dim), device=self.device, dtype=torch.float32)
            return empty, empty
        blocks_per_tok = (self.num_kv_heads * self.head_dim) // Q8_0_BLOCK_SIZE
        with torch.cuda.device(self.device) if self.device.type == "cuda" else nullcontext():
            if self.device.type == "cuda":
                stream = torch.cuda.current_stream(self.device)
                stream.wait_event(self._tail)
                for block in self.k_blocks + self.v_blocks:
                    block.record_stream(stream)
            k_cat = torch.cat(self.k_blocks, dim=0)
            v_cat = torch.cat(self.v_blocks, dim=0)
            k_f32 = dequantize_q8_0(k_cat, seq_len * blocks_per_tok).view(seq_len, self.num_kv_heads, self.head_dim)
            v_f32 = dequantize_q8_0(v_cat, seq_len * blocks_per_tok).view(seq_len, self.num_kv_heads, self.head_dim)
            if self.device.type == "cuda":
                self._tail = stream.record_event()
        return k_f32, v_f32
