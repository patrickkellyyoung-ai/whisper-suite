"""GPU-resident Q4_K dequantization and batched linear projection on CUDA (ATLAS-344).

Q4_K weights stay PACKED in VRAM (144 bytes per 256 weights = 4.5 bits/weight, the GGUF block layout,
byte-for-byte). ``q4_k_linear`` computes ``y = x @ W.T (+ bias)`` by dequantizing the weight on the fly in
row chunks - the full-precision weight matrix is never materialized, so peak extra memory is one chunk.

Everything runs as vectorized torch ops on the weight's CUDA device (no nvcc / extension build needed) and is
bit-for-bit the ggml ``dequantize_row_q4_K`` math:

    block (144 B) = d:f16 | dmin:f16 | scales:12 B (8 x 6-bit scale + 8 x 6-bit min) | qs:128 B (256 x 4-bit)
    value[j, half, l] = d*sc[2j+half] * nibble - dmin*mn[2j+half]      (low nibbles first, then high nibbles)

Compute dtypes: float32, float16, bfloat16 (weights are dequantized in float32 and rounded once to the compute dtype).

Pass token on self-test: ATLAS-344 PASS
"""
from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

import torch

_ROOT = Path(__file__).resolve().parent.parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

QK_K = 256
BLOCK_BYTES = 144
SUPPORTED_DTYPES = (torch.float32, torch.float16, torch.bfloat16)


class Q4KError(ValueError):
    """Invalid Q4_K buffer, shape, device or dtype."""


def _unpack_scales(sc12: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """ggml ``get_scale_min_k4`` for all 8 sub-blocks at once: int32 [n, 8] scales and mins."""
    s = sc12.to(torch.int32)
    scales = torch.cat([s[:, 0:4] & 63, (s[:, 8:12] & 0xF) | ((s[:, 0:4] >> 6) << 4)], dim=1)
    mins = torch.cat([s[:, 4:8] & 63, (s[:, 8:12] >> 4) | ((s[:, 4:8] >> 6) << 4)], dim=1)
    return scales, mins


def dequantize_q4_k_blocks(blocks: torch.Tensor, dtype: torch.dtype = torch.float32) -> torch.Tensor:
    """uint8 [n, 144] packed Q4_K blocks -> ``dtype`` [n, 256], on the blocks' device."""
    if blocks.dtype != torch.uint8 or blocks.dim() != 2 or blocks.shape[1] != BLOCK_BYTES:
        raise Q4KError(f"expected uint8 [n, {BLOCK_BYTES}] blocks, got {blocks.dtype} {tuple(blocks.shape)}")
    if dtype not in SUPPORTED_DTYPES:
        raise Q4KError(f"unsupported compute dtype {dtype}; use one of {SUPPORTED_DTYPES}")
    n = blocks.shape[0]
    if n == 0:
        return torch.empty((0, QK_K), dtype=dtype, device=blocks.device)
    d = blocks[:, 0:2].contiguous().view(torch.float16).to(torch.float32)      # [n, 1]
    dmin = blocks[:, 2:4].contiguous().view(torch.float16).to(torch.float32)   # [n, 1]
    sc, mn = _unpack_scales(blocks[:, 4:16])
    dd = d * sc.to(torch.float32)                                              # [n, 8]
    mm = dmin * mn.to(torch.float32)                                           # [n, 8]
    qs = blocks[:, 16:144].reshape(n, 4, 32).to(torch.int32)
    lo = dd[:, 0::2, None] * (qs & 0xF).to(torch.float32) - mm[:, 0::2, None]
    hi = dd[:, 1::2, None] * (qs >> 4).to(torch.float32) - mm[:, 1::2, None]
    return torch.stack([lo, hi], dim=2).reshape(n, QK_K).to(dtype)


@dataclass
class Q4KWeights:
    """Packed Q4_K weight matrix [out_features, in_features] resident on one CUDA device."""

    packed: torch.Tensor      # uint8 [out_features, blocks_per_row * 144], contiguous, on CUDA
    in_features: int
    out_features: int

    def __post_init__(self) -> None:
        if self.in_features <= 0 or self.in_features % QK_K:
            raise Q4KError(f"in_features {self.in_features} must be a positive multiple of {QK_K} (whole Q4_K blocks per row)")
        if self.out_features <= 0:
            raise Q4KError(f"out_features must be positive, got {self.out_features}")
        if self.packed.dtype != torch.uint8:
            raise Q4KError(f"packed data must be uint8, got {self.packed.dtype}")
        if not self.packed.is_cuda:
            raise Q4KError("packed Q4_K weights must live on a CUDA device")
        expected = (self.out_features, self.blocks_per_row * BLOCK_BYTES)
        if tuple(self.packed.shape) != expected:
            raise Q4KError(f"packed shape {tuple(self.packed.shape)} != expected {expected}")
        if not self.packed.is_contiguous():
            self.packed = self.packed.contiguous()

    # -- construction -------------------------------------------------------------------------------------
    @classmethod
    def from_packed(cls, raw: Any, in_features: int, out_features: int, device: str | torch.device = "cuda:0") -> "Q4KWeights":
        """``raw``: bytes-like or uint8 tensor/array of exactly out_features*in_features/256*144 bytes."""
        if in_features <= 0 or in_features % QK_K:
            raise Q4KError(f"in_features {in_features} must be a positive multiple of {QK_K}")
        want = out_features * (in_features // QK_K) * BLOCK_BYTES
        if isinstance(raw, torch.Tensor):
            t = raw.reshape(-1)
            if t.dtype != torch.uint8:
                raise Q4KError(f"packed data must be uint8, got {t.dtype}")
        else:
            import warnings

            import numpy as np

            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                try:
                    t = torch.from_numpy(np.frombuffer(raw, dtype=np.uint8))
                except (TypeError, ValueError) as exc:
                    raise Q4KError(f"cannot read packed bytes from {type(raw).__name__}: {exc}") from exc
        if t.numel() != want:
            raise Q4KError(f"expected {want} packed bytes for [{out_features} x {in_features}] Q4_K, got {t.numel()}")
        dev = torch.device(device)
        if dev.type != "cuda":
            raise Q4KError(f"device must be CUDA, got {dev}")
        return cls(t.to(dev).reshape(out_features, -1), in_features, out_features)

    @classmethod
    def from_gguf(cls, source: Any, tensor_name: str, rows: Optional[tuple[int, int]] = None,
                  device: str | torch.device = "cuda:0") -> "Q4KWeights":
        """Upload a Q4_K tensor (or rows [r0, r1)) of an open ``GgufTensorSource(packed_quants=True)`` straight from the mmap."""
        info = next((t for t in source.list_tensors() if t.name == tensor_name), None)
        if info is None:
            raise KeyError(f"Tensor not found: {tensor_name}")
        if info.dtype != "Q4_K" or len(info.shape) != 2:
            raise Q4KError(f"{tensor_name}: need a 2-D Q4_K tensor, got {info.dtype} {tuple(info.shape)}")
        in_f, out_f = info.shape[0], info.shape[1]  # GGUF ne order: ne0 = in_features
        r0, r1 = rows if rows is not None else (0, out_f)
        if not (0 <= r0 < r1 <= out_f):
            raise Q4KError(f"row range {rows} outside [0, {out_f}]")
        row_bytes = in_f // QK_K * BLOCK_BYTES
        view = source.read_tensor_view(tensor_name)[r0 * row_bytes:r1 * row_bytes]
        try:
            return cls.from_packed(view, in_f, r1 - r0, device)
        finally:
            view.release()

    # -- properties -------------------------------------------------------------------------------------------
    @property
    def blocks_per_row(self) -> int:
        return self.in_features // QK_K

    @property
    def nbytes_packed(self) -> int:
        return self.packed.numel()

    @property
    def device(self) -> torch.device:
        return self.packed.device

    # -- compute ------------------------------------------------------------------------------------------------
    def dequantize(self, dtype: torch.dtype = torch.float16, rows: Optional[tuple[int, int]] = None) -> torch.Tensor:
        r0, r1 = rows if rows is not None else (0, self.out_features)
        if not (0 <= r0 <= r1 <= self.out_features):
            raise Q4KError(f"row range {rows} outside [0, {self.out_features}]")
        blocks = self.packed[r0:r1].reshape(-1, BLOCK_BYTES)
        return dequantize_q4_k_blocks(blocks, dtype).reshape(r1 - r0, self.in_features)

    def linear(self, x: torch.Tensor, bias: Optional[torch.Tensor] = None, chunk_rows: int = 256) -> torch.Tensor:
        """y = x @ W.T (+ bias); x is [..., in_features] on this device in float32/float16/bfloat16."""
        return q4_k_linear(x, self, bias, chunk_rows)


def q4_k_linear(x: torch.Tensor, w: Q4KWeights, bias: Optional[torch.Tensor] = None, chunk_rows: int = 256) -> torch.Tensor:
    """Batched projection with on-the-fly dequantization in ``chunk_rows``-row slices."""
    if x.dtype not in SUPPORTED_DTYPES:
        raise Q4KError(f"x dtype {x.dtype} unsupported; use one of {SUPPORTED_DTYPES}")
    if x.device != w.device:
        raise Q4KError(f"x is on {x.device} but the weights are on {w.device}")
    if x.dim() < 1 or x.shape[-1] != w.in_features:
        raise Q4KError(f"x last dim {tuple(x.shape)} != in_features {w.in_features}")
    if isinstance(chunk_rows, bool) or not isinstance(chunk_rows, int) or chunk_rows <= 0:
        raise Q4KError(f"chunk_rows must be a positive integer, got {chunk_rows!r}")
    if bias is not None and (bias.dim() != 1 or bias.shape[0] != w.out_features or bias.device != w.device):
        raise Q4KError(f"bias must be a 1-D tensor of {w.out_features} on {w.device}, got {tuple(bias.shape)} on {bias.device}")
    lead = x.shape[:-1]
    x2 = x.reshape(-1, w.in_features)
    y = torch.empty((x2.shape[0], w.out_features), dtype=x.dtype, device=x.device)
    for r0 in range(0, w.out_features, chunk_rows):
        r1 = min(r0 + chunk_rows, w.out_features)
        wt = w.dequantize(x.dtype, (r0, r1))          # [r1-r0, in] in the compute dtype; freed each iteration
        y[:, r0:r1] = x2 @ wt.t()
        del wt
    if bias is not None:
        y += bias.to(x.dtype)
    return y.reshape(*lead, w.out_features)


# ----------------------------------------------------------------------------- self-test


def main() -> int:
    """Quick GPU sanity check, then the full pytest-style suite; token only if everything passes."""
    if not torch.cuda.is_available():
        print("ATLAS-344 SKIP (no CUDA device; nothing was verified)")
        return 2
    import importlib.util

    import numpy as np

    from atlas.quant import k_quants

    rng = np.random.default_rng(344)
    raw = rng.integers(0, 256, size=(64, BLOCK_BYTES), dtype=np.uint8)
    raw[:, 0:4] = rng.uniform(0.001, 0.05, size=(64, 2)).astype(np.float16).view(np.uint8).reshape(64, 4)
    w = Q4KWeights.from_packed(raw.tobytes(), 256 * 4, 16, "cuda:0")
    got = w.dequantize(torch.float32).cpu().numpy().reshape(-1)
    want = k_quants.dequantize(raw, "Q4_K")
    diff = float(np.abs(got - want).max())
    print(f"  [{'ok' if diff <= 1e-6 else 'FAIL'}] quick check: GPU dequant vs CPU reference max diff {diff:.3g}")
    if diff > 1e-6:
        print("ATLAS-344 FAIL")
        return 1
    tests = _ROOT / "tests" / "test_cuda_q4_k.py"
    if not tests.is_file():
        print("ATLAS-344 FAIL (tests/test_cuda_q4_k.py is missing)")
        return 1
    spec = importlib.util.spec_from_file_location("_atlas344_tests", tests)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    if mod.main() != 0:
        print("ATLAS-344 FAIL")
        return 1
    print("ATLAS-344 PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
