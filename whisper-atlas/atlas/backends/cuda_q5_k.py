"""GPU-resident Q5_K dequantization and linear projection on CUDA (ATLAS-345).

The weight stays PACKED in VRAM as raw GGML ``block_q5_K`` bytes (176 B per 256 weights = 5.5 bits/weight) inside
a ``CudaQuantBuffer``.  ``Q5KLinear.forward`` decodes it on the fly, a bounded group of output rows at a time,
straight into the matmul, so the dense float matrix is never materialized: peak extra VRAM is one row chunk
(``chunk_elements`` * 4 bytes) regardless of the layer size.

Block layout (ggml ``block_q5_K``): ``d`` f16, ``dmin`` f16, ``scales[12]`` (eight 6-bit scales + eight 6-bit mins
packed as in ``get_scale_min_k4``), ``qh[32]`` (5th bits), ``qs[128]`` (low nibbles).  Sub-block ``j`` of 32 weights is
``d*sc[j]*q - dmin*mn[j]`` with ``q`` the 5-bit value.  The decode is validated against ggml's C
``dequantize_row_q5_K`` in ``tests/test_cuda_q5_k.py``.
"""
from __future__ import annotations

from typing import Any, Optional, Tuple

import torch

from atlas.backends.cuda_quant_buffer import CudaQuantBuffer
from atlas.errors import InvalidModelError

QK_K = 256
BLOCK_BYTES = 176
QTYPE = "Q5_K"
DEFAULT_CHUNK_ELEMENTS = 1 << 20  # 1M weights (4 MB of fp32 scratch)


def unpack_scales_mins(sc12: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """ggml ``get_scale_min_k4`` for all 8 sub-blocks. ``sc12``: (n, 12) uint8 -> two (n, 8) int32 tensors."""
    q = sc12.to(torch.int32)
    lo_sc = q[:, 0:4] & 63
    lo_mn = q[:, 4:8] & 63
    hi_sc = (q[:, 8:12] & 0xF) | ((q[:, 0:4] >> 6) << 4)
    hi_mn = (q[:, 8:12] >> 4) | ((q[:, 4:8] >> 6) << 4)
    return torch.cat([lo_sc, hi_sc], dim=1), torch.cat([lo_mn, hi_mn], dim=1)


def dequant_q5_k(blocks: torch.Tensor, out_dtype: torch.dtype = torch.float32) -> torch.Tensor:
    """Dequantize ``(n_blocks, 176)`` uint8 blocks (any device) into ``(n_blocks, 256)`` floats on the same device."""
    if blocks.dtype != torch.uint8 or blocks.dim() != 2 or blocks.shape[1] != BLOCK_BYTES:
        raise InvalidModelError(f"Q5_K blocks must be uint8 (n, {BLOCK_BYTES}), got {blocks.dtype} {tuple(blocks.shape)}")
    d = blocks[:, 0:2].contiguous().view(torch.float16).to(torch.float32)      # (n, 1)
    dmin = blocks[:, 2:4].contiguous().view(torch.float16).to(torch.float32)   # (n, 1)
    sc, mn = unpack_scales_mins(blocks[:, 4:16])
    sc, mn = sc.to(torch.float32), mn.to(torch.float32)
    qh = blocks[:, 16:48].to(torch.int32)
    qs = blocks[:, 48:176].to(torch.int32)
    out = torch.empty((blocks.shape[0], QK_K), dtype=torch.float32, device=blocks.device)
    for c in range(4):
        ql = qs[:, 32 * c: 32 * c + 32]
        lo = (ql & 0xF) + (((qh >> (2 * c)) & 1) << 4)
        hi = (ql >> 4) + (((qh >> (2 * c + 1)) & 1) << 4)
        out[:, 64 * c: 64 * c + 32] = (d * sc[:, 2 * c: 2 * c + 1]) * lo - dmin * mn[:, 2 * c: 2 * c + 1]
        out[:, 64 * c + 32: 64 * c + 64] = (d * sc[:, 2 * c + 1: 2 * c + 2]) * hi - dmin * mn[:, 2 * c + 1: 2 * c + 2]
    return out if out_dtype == torch.float32 else out.to(out_dtype)


class Q5KLinear:
    """``y = x @ W.T`` with ``W`` of shape ``(out_features, in_features)`` held as packed Q5_K on a CUDA device."""

    def __init__(self, buf: CudaQuantBuffer, chunk_elements: int = DEFAULT_CHUNK_ELEMENTS) -> None:
        if buf.quant_type.upper() != QTYPE:
            raise InvalidModelError(f"{buf.name}: expected a {QTYPE} buffer, got {buf.quant_type}")
        if len(buf.logical_shape) != 2:
            raise InvalidModelError(f"{buf.name}: Q5KLinear needs a 2-D (out, in) weight, got {buf.logical_shape}")
        out_f, in_f = buf.logical_shape
        if in_f % QK_K:
            raise InvalidModelError(f"{buf.name}: in_features {in_f} is not a multiple of {QK_K}")
        need = out_f * (in_f // QK_K) * BLOCK_BYTES
        if buf.packed_bytes != need:
            raise InvalidModelError(f"{buf.name}: Q5_K {buf.logical_shape} needs {need} bytes, buffer holds {buf.packed_bytes}")
        if chunk_elements < QK_K:
            raise ValueError("chunk_elements must be >= 256")
        self.buf = buf
        self.out_features, self.in_features = int(out_f), int(in_f)
        self.blocks_per_row = in_f // QK_K
        self.rows_per_chunk = max(1, chunk_elements // in_f)
        self._blocks = buf.data.view(out_f * self.blocks_per_row, BLOCK_BYTES)

    @classmethod
    def from_packed(cls, name: str, raw: Any, shape: Tuple[int, int], device: str | torch.device = "cuda:0",
                    chunk_elements: int = DEFAULT_CHUNK_ELEMENTS) -> "Q5KLinear":
        """Upload raw packed Q5_K bytes (bytes / memoryview / numpy uint8) to ``device`` as the layer's weight."""
        if len(shape) != 2:
            raise InvalidModelError(f"{name}: shape must be (out, in)")
        if hasattr(raw, "dtype") and not isinstance(raw, torch.Tensor):  # numpy array
            raw = bytes(raw)
        buf = CudaQuantBuffer.from_packed_bytes(name, QTYPE, tuple(shape), raw, device=device)
        return cls(buf, chunk_elements)

    @classmethod
    def from_gguf(cls, src: Any, name: str, device: str | torch.device = "cuda:0", rows: Optional[int] = None,
                  chunk_elements: int = DEFAULT_CHUNK_ELEMENTS) -> "Q5KLinear":
        """Load a Q5_K tensor of a ``GgufTensorSource(path, packed_quants=True)`` (optionally only its first ``rows``)."""
        info = next(t for t in src.list_tensors() if t.name == name)
        if info.dtype != QTYPE:
            raise InvalidModelError(f"{name}: tensor is {info.dtype}, not {QTYPE}")
        in_f, out_f = info.shape[0], info.shape[1]
        view = src.read_tensor_view(name)
        row_bytes = in_f // QK_K * BLOCK_BYTES
        n = out_f if rows is None else min(rows, out_f)
        raw = bytes(view[: n * row_bytes])
        view.release()
        return cls.from_packed(name, raw, (n, in_f), device, chunk_elements)

    @property
    def device(self) -> torch.device:
        return self.buf.device

    @property
    def packed_bytes(self) -> int:
        return self.buf.packed_bytes

    def dequantize(self, dtype: torch.dtype = torch.float32) -> torch.Tensor:
        """Whole dense matrix (diagnostics/tests only: this is exactly what ``forward`` avoids)."""
        return dequant_q5_k(self._blocks, dtype).reshape(self.out_features, self.in_features)

    @torch.no_grad()
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not isinstance(x, torch.Tensor) or x.device != self.device:
            raise ValueError(f"input must be a tensor on {self.device}")
        if x.shape[-1] != self.in_features:
            raise ValueError(f"Input dim {x.shape[-1]} != in_features {self.in_features} for {self.buf.name}")
        if x.dtype not in (torch.float32, torch.float16, torch.bfloat16):
            raise ValueError(f"unsupported input dtype {x.dtype}")
        y = torch.empty(x.shape[:-1] + (self.out_features,), dtype=x.dtype, device=x.device)
        bpr = self.blocks_per_row
        for r0 in range(0, self.out_features, self.rows_per_chunk):
            r1 = min(self.out_features, r0 + self.rows_per_chunk)
            w = dequant_q5_k(self._blocks[r0 * bpr: r1 * bpr], x.dtype).reshape(r1 - r0, self.in_features)
            y[..., r0:r1] = x @ w.T
        return y

    __call__ = forward
