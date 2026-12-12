"""GPU-resident Q5_0 / Q5_1 / Q8_0 packed linear layers on CUDA (ATLAS-351).

Weights stay packed in VRAM (``CudaQuantBuffer``) and are decoded on the fly, a bounded group of output rows at a
time, straight into the matmul; the dense float matrix is never materialized.  Layouts (ggml, 32 weights/block):

* ``block_q5_0`` 22 B: ``d`` f16, ``qh`` u32 (5th bits), ``qs[16]`` nibbles;  ``y = d * (q5 - 16)``
* ``block_q5_1`` 24 B: ``d`` f16, ``m`` f16, ``qh`` u32, ``qs[16]``;           ``y = d * q5 + m``
* ``block_q8_0`` 34 B: ``d`` f16, ``qs[32]`` int8;                              ``y = d * q``

For the 5-bit types element ``j`` (0..15) is the low nibble of ``qs[j]`` plus bit ``j`` of ``qh``, element ``j+16``
is the high nibble plus bit ``j+16``.  All three decoders are validated against ggml's C ``dequantize_row_*`` in
``tests/test_cuda_q_legacy.py``.
"""
from __future__ import annotations

from typing import Any, Callable, Dict, Optional, Tuple

import torch

from atlas.backends.cuda_quant_buffer import CudaQuantBuffer
from atlas.errors import InvalidModelError

QK = 32
BLOCK_BYTES: Dict[str, int] = {"Q5_0": 22, "Q5_1": 24, "Q8_0": 34}
DEFAULT_CHUNK_ELEMENTS = 1 << 20


def _f16(b: torch.Tensor) -> torch.Tensor:
    return b.contiguous().view(torch.float16).to(torch.float32)  # (n, 1)


def _qh_bits(b: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """The two (n, 16) tensors of '5th bit << 4' for elements j and j+16, from the u32 ``qh`` in ``b`` (n, 4)."""
    qh = b.to(torch.int64)
    qh = qh[:, 0] | (qh[:, 1] << 8) | (qh[:, 2] << 16) | (qh[:, 3] << 24)
    j = torch.arange(16, device=b.device, dtype=torch.int64)
    return ((qh[:, None] >> j) & 1) << 4, ((qh[:, None] >> (j + 16)) & 1) << 4


def dequant_q5_0(blocks: torch.Tensor) -> torch.Tensor:
    d = _f16(blocks[:, 0:2])
    xh0, xh1 = _qh_bits(blocks[:, 2:6])
    qs = blocks[:, 6:22].to(torch.int64)
    lo = (qs & 0xF) | xh0
    hi = (qs >> 4) | xh1
    return torch.cat([(lo - 16).to(torch.float32) * d, (hi - 16).to(torch.float32) * d], dim=1)


def dequant_q5_1(blocks: torch.Tensor) -> torch.Tensor:
    d, m = _f16(blocks[:, 0:2]), _f16(blocks[:, 2:4])
    xh0, xh1 = _qh_bits(blocks[:, 4:8])
    qs = blocks[:, 8:24].to(torch.int64)
    lo = (qs & 0xF) | xh0
    hi = (qs >> 4) | xh1
    return torch.cat([lo.to(torch.float32) * d + m, hi.to(torch.float32) * d + m], dim=1)


def dequant_q8_0(blocks: torch.Tensor) -> torch.Tensor:
    d = _f16(blocks[:, 0:2])
    q = blocks[:, 2:34].contiguous().view(torch.int8).to(torch.float32)
    return q * d


DECODERS: Dict[str, Callable[[torch.Tensor], torch.Tensor]] = {"Q5_0": dequant_q5_0, "Q5_1": dequant_q5_1, "Q8_0": dequant_q8_0}


def dequantize(qtype: str, blocks: torch.Tensor, out_dtype: torch.dtype = torch.float32) -> torch.Tensor:
    """Decode ``(n_blocks, block_bytes)`` uint8 blocks into ``(n_blocks, 32)`` floats on the same device."""
    qt = qtype.upper()
    if qt not in DECODERS:
        raise InvalidModelError(f"unsupported legacy quant type {qtype!r}; supported: {sorted(DECODERS)}")
    if blocks.dtype != torch.uint8 or blocks.dim() != 2 or blocks.shape[1] != BLOCK_BYTES[qt]:
        raise InvalidModelError(f"{qt} blocks must be uint8 (n, {BLOCK_BYTES[qt]}), got {blocks.dtype} {tuple(blocks.shape)}")
    out = DECODERS[qt](blocks)
    return out if out_dtype == torch.float32 else out.to(out_dtype)


class QLegacyLinear:
    """``y = x @ W.T`` with ``W`` of shape ``(out_features, in_features)`` held as packed Q5_0 / Q5_1 / Q8_0 on CUDA."""

    def __init__(self, buf: CudaQuantBuffer, chunk_elements: int = DEFAULT_CHUNK_ELEMENTS) -> None:
        qt = buf.quant_type.upper()
        if qt not in DECODERS:
            raise InvalidModelError(f"{buf.name}: expected one of {sorted(DECODERS)}, got {buf.quant_type}")
        if len(buf.logical_shape) != 2:
            raise InvalidModelError(f"{buf.name}: needs a 2-D (out, in) weight, got {buf.logical_shape}")
        out_f, in_f = buf.logical_shape
        if in_f % QK:
            raise InvalidModelError(f"{buf.name}: in_features {in_f} is not a multiple of {QK}")
        need = out_f * (in_f // QK) * BLOCK_BYTES[qt]
        if buf.packed_bytes != need:
            raise InvalidModelError(f"{buf.name}: {qt} {buf.logical_shape} needs {need} bytes, buffer holds {buf.packed_bytes}")
        if chunk_elements < QK:
            raise ValueError("chunk_elements must be >= 32")
        self.qtype, self.buf = qt, buf
        self.out_features, self.in_features = int(out_f), int(in_f)
        self.blocks_per_row = in_f // QK
        self.rows_per_chunk = max(1, chunk_elements // in_f)
        self._blocks = buf.data.view(out_f * self.blocks_per_row, BLOCK_BYTES[qt])

    @classmethod
    def from_packed(cls, name: str, qtype: str, raw: Any, shape: Tuple[int, int], device: str | torch.device = "cuda:0",
                    chunk_elements: int = DEFAULT_CHUNK_ELEMENTS) -> "QLegacyLinear":
        if len(shape) != 2:
            raise InvalidModelError(f"{name}: shape must be (out, in)")
        if hasattr(raw, "dtype") and not isinstance(raw, torch.Tensor):
            raw = bytes(raw)
        return cls(CudaQuantBuffer.from_packed_bytes(name, qtype.upper(), tuple(shape), raw, device=device, block_size=QK),
                   chunk_elements)

    @classmethod
    def from_gguf(cls, src: Any, name: str, device: str | torch.device = "cuda:0", rows: Optional[int] = None,
                  chunk_elements: int = DEFAULT_CHUNK_ELEMENTS) -> "QLegacyLinear":
        info = next(t for t in src.list_tensors() if t.name == name)
        if info.dtype not in DECODERS:
            raise InvalidModelError(f"{name}: tensor is {info.dtype}, expected one of {sorted(DECODERS)}")
        in_f, out_f = info.shape[0], info.shape[1]
        row_bytes = in_f // QK * BLOCK_BYTES[info.dtype]
        n = out_f if rows is None else min(rows, out_f)
        view = src.read_tensor_view(name)
        raw = bytes(view[: n * row_bytes])
        view.release()
        return cls.from_packed(name, info.dtype, raw, (n, in_f), device, chunk_elements)

    @property
    def device(self) -> torch.device:
        return self.buf.device

    @property
    def packed_bytes(self) -> int:
        return self.buf.packed_bytes

    def dequantize(self, dtype: torch.dtype = torch.float32) -> torch.Tensor:
        """Dense matrix (diagnostics/tests only: exactly what ``forward`` avoids)."""
        return dequantize(self.qtype, self._blocks, dtype).reshape(self.out_features, self.in_features)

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
            w = dequantize(self.qtype, self._blocks[r0 * bpr: r1 * bpr], x.dtype).reshape(r1 - r0, self.in_features)
            y[..., r0:r1] = x @ w.T
        return y

    __call__ = forward
