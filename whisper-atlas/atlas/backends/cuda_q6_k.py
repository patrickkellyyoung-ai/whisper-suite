"""GPU-resident Q6_K weights with on-the-fly dequantization (ATLAS-346).

``Q6KLinear`` keeps a Q6_K weight matrix in VRAM *packed*: 210 bytes per 256
weights (0.82 B/weight, 4.9x smaller than float32), exactly as it sits in a
GGUF file. ``forward`` never builds the full float32 matrix. It walks the
output rows in chunks, expands one chunk of blocks to float32 on the GPU with
vectorized CUDA tensor ops, multiplies it with the activations, and lets the
chunk go before decoding the next, so peak extra VRAM is bounded by
``chunk_bytes`` however large the matrix is. That is the shape of an lm_head or
any linear projection whose weights would not fit expanded.

The block decode is a CUDA port of ``atlas.quant.k_quants`` (ATLAS-319), which
is bit-exact to ggml's C reference. Every intermediate is its own float32
operation in the C order ``(d * sc) * q``, so the GPU dequantized values are
bit-identical to the CPU reference; only the matmul accumulation order differs
(float32, TF32 explicitly disabled), which is where the ~1e-5 GPU-vs-CPU
difference comes from.

Q6_K layout (256 weights, 210 bytes): ``ql[128] | qh[64] | int8 scales[16] |
f16 d``. Weight rows are stored consecutively, ``in_features / 256`` blocks per
row, so ``in_features`` must be a multiple of 256.

This module needs a CUDA device and says so plainly when there is none; CPU
fallback and OOM handling belong to the separate OOM-guard component.
"""

from __future__ import annotations

import contextlib
import sys
from typing import Any, Iterator, Optional, Union

import torch

try:
    import atlas  # noqa: F401
except ImportError:  # run as a script: python atlas/backends/cuda_q6_k.py
    from pathlib import Path as _Path

    sys.path.insert(0, str(_Path(__file__).resolve().parent.parent.parent))

from atlas.backends.cuda_quant_buffer import CudaQuantBuffer  # noqa: E402

QK_K = 256
Q6K_BLOCK_BYTES = 210
DEFAULT_CHUNK_BYTES = 8 << 20  # float32 bytes of dequantized weight expanded per step


class CudaQ6KError(ValueError):
    """No CUDA device, or weight/activation data that does not fit the Q6_K layout."""


def resolve_cuda_device(device: Union[str, torch.device]) -> torch.device:
    dev = torch.device(device)
    if dev.type != "cuda":
        raise CudaQ6KError(f"Q6_K kernels need a CUDA device, got {dev}")
    if not torch.cuda.is_available():
        raise CudaQ6KError("CUDA is not available on this machine")
    if dev.index is not None and dev.index >= torch.cuda.device_count():
        raise CudaQ6KError(f"cuda:{dev.index} does not exist ({torch.cuda.device_count()} device(s) present)")
    return dev


def q6_k_blocks_to_f32(blocks: torch.Tensor) -> torch.Tensor:
    """Dequantize Q6_K blocks (``uint8 [n, 210]``, on any device) to float32 ``[n, 256]``.

    Vectorized over all blocks; bit-identical to ggml's ``dequantize_row_q6_K``.
    """
    if blocks.dtype != torch.uint8 or blocks.dim() != 2 or blocks.shape[1] != Q6K_BLOCK_BYTES:
        raise CudaQ6KError(f"expected uint8 [n, {Q6K_BLOCK_BYTES}] blocks, got {tuple(blocks.shape)} {blocks.dtype}")
    n = blocks.shape[0]
    ql = blocks[:, 0:128].to(torch.int32).reshape(n, 2, 64)
    qh = blocks[:, 128:192].to(torch.int32).reshape(n, 2, 32)
    sc = blocks[:, 192:208].contiguous().view(torch.int8).reshape(n, 2, 4, 2).to(torch.float32)
    d = blocks[:, 208:210].contiguous().view(torch.float16).reshape(n).to(torch.float32)
    a, b = ql[:, :, 0:32], ql[:, :, 32:64]
    q = torch.stack([
        ((a & 0xF) | (((qh >> 0) & 3) << 4)) - 32,
        ((b & 0xF) | (((qh >> 2) & 3) << 4)) - 32,
        ((a >> 4) | (((qh >> 4) & 3) << 4)) - 32,
        ((b >> 4) | (((qh >> 6) & 3) << 4)) - 32,
    ], dim=2).reshape(n, 2, 4, 2, 16)
    scaled = d[:, None, None, None, None] * sc[..., None]  # (d * sc) first, as in the C reference
    return (scaled * q.to(torch.float32)).reshape(n, QK_K)


@contextlib.contextmanager
def _full_precision_matmul() -> Iterator[None]:
    """Force true float32 matmuls (no TF32) for the duration, restoring the caller's setting."""
    previous = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    try:
        yield
    finally:
        torch.backends.cuda.matmul.allow_tf32 = previous


class Q6KLinear:
    """``y = x @ W.T (+ bias)`` for a Q6_K weight ``W [out_features, in_features]`` held packed in VRAM."""

    def __init__(self, buffer: CudaQuantBuffer, bias: Optional[torch.Tensor] = None,
                 chunk_bytes: int = DEFAULT_CHUNK_BYTES) -> None:
        if buffer.quant_type.upper() != "Q6_K":
            raise CudaQ6KError(f"buffer holds {buffer.quant_type}, not Q6_K")
        if len(buffer.logical_shape) != 2:
            raise CudaQ6KError(f"weight must be 2-D [out, in], got shape {buffer.logical_shape}")
        out_features, in_features = (int(s) for s in buffer.logical_shape)
        if out_features <= 0 or in_features <= 0 or in_features % QK_K:
            raise CudaQ6KError(f"in_features must be a positive multiple of {QK_K}, got {in_features}")
        expected = out_features * (in_features // QK_K) * Q6K_BLOCK_BYTES
        if buffer.packed_bytes != expected:
            raise CudaQ6KError(f"packed buffer is {buffer.packed_bytes} bytes; a {out_features}x{in_features} "
                               f"Q6_K weight needs {expected}")
        if buffer.device.type != "cuda":
            raise CudaQ6KError(f"buffer must live on a CUDA device, it is on {buffer.device}")
        if not isinstance(chunk_bytes, int) or chunk_bytes <= 0:
            raise CudaQ6KError("chunk_bytes must be a positive integer")
        if bias is not None and tuple(bias.shape) != (out_features,):
            raise CudaQ6KError(f"bias must have shape ({out_features},), got {tuple(bias.shape)}")
        self.buffer = buffer
        self.out_features, self.in_features = out_features, in_features
        self.chunk_bytes = chunk_bytes
        self.bias = bias.to(device=buffer.device, dtype=torch.float32) if bias is not None else None
        self._blocks_per_row = in_features // QK_K
        self._blocks = buffer.data.reshape(out_features * self._blocks_per_row, Q6K_BLOCK_BYTES)

    @classmethod
    def from_bytes(cls, raw: Any, out_features: int, in_features: int, *, device: Union[str, torch.device] = "cuda:0",
                   bias: Optional[torch.Tensor] = None, name: str = "q6_k.weight",
                   chunk_bytes: int = DEFAULT_CHUNK_BYTES) -> "Q6KLinear":
        """Upload packed Q6_K bytes straight to VRAM (no float expansion) and wrap them."""
        dev = resolve_cuda_device(device)
        expected = out_features * (in_features // QK_K) * Q6K_BLOCK_BYTES if in_features % QK_K == 0 else -1
        if isinstance(raw, torch.Tensor):
            nbytes = raw.numel() * raw.element_size()
        else:
            nbytes = len(raw) if not hasattr(raw, "nbytes") else raw.nbytes
        if expected < 0 or nbytes != expected:
            raise CudaQ6KError(f"{nbytes} bytes cannot be a {out_features}x{in_features} Q6_K weight "
                               f"(in_features must be a multiple of {QK_K}; expected {expected} bytes)")
        buf = CudaQuantBuffer.from_packed_bytes(name, "Q6_K", (out_features, in_features), raw, device=dev)
        return cls(buf, bias=bias, chunk_bytes=chunk_bytes)

    # -- facts ----------------------------------------------------------------------------
    @property
    def device(self) -> torch.device:
        return self.buffer.device

    @property
    def packed_bytes(self) -> int:
        return self.buffer.packed_bytes

    @property
    def f32_bytes(self) -> int:
        """What the weight would cost if expanded to float32 (never allocated at once)."""
        return self.out_features * self.in_features * 4

    @property
    def rows_per_chunk(self) -> int:
        return max(1, self.chunk_bytes // (self.in_features * 4))

    # -- dequantization ---------------------------------------------------------------------
    def dequantize_rows(self, start: int, stop: int) -> torch.Tensor:
        """Float32 weights of rows ``[start, stop)`` as a fresh ``[stop-start, in_features]`` tensor."""
        if not 0 <= start <= stop <= self.out_features:
            raise CudaQ6KError(f"row range [{start}, {stop}) is outside 0..{self.out_features}")
        lo, hi = start * self._blocks_per_row, stop * self._blocks_per_row
        return q6_k_blocks_to_f32(self._blocks[lo:hi]).reshape(stop - start, self.in_features)

    def dequantize(self) -> torch.Tensor:
        """The whole float32 matrix. Allocates ``f32_bytes``: for tests and debugging, not for inference."""
        return self.dequantize_rows(0, self.out_features)

    # -- the projection ----------------------------------------------------------------------
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """``x [..., in_features]`` -> ``[..., out_features]`` float32 (any float dtype / device in)."""
        if not isinstance(x, torch.Tensor) or not (x.is_floating_point()):
            raise CudaQ6KError("x must be a floating-point torch.Tensor")
        if x.dim() == 0 or x.shape[-1] != self.in_features:
            raise CudaQ6KError(f"x last dimension must be {self.in_features}, got shape {tuple(x.shape)}")
        flat = x.reshape(-1, self.in_features).to(device=self.device, dtype=torch.float32)
        y = torch.empty(flat.shape[0], self.out_features, dtype=torch.float32, device=self.device)
        step = self.rows_per_chunk
        with _full_precision_matmul():
            for r0 in range(0, self.out_features, step):
                r1 = min(r0 + step, self.out_features)
                y[:, r0:r1] = flat @ self.dequantize_rows(r0, r1).T  # the chunk is freed on the next iteration
        if self.bias is not None:
            y += self.bias
        return y.reshape(*x.shape[:-1], self.out_features)

    __call__ = forward

    def gemv(self, x: torch.Tensor) -> torch.Tensor:
        """Matrix-vector product for one activation vector ``x [in_features]`` -> ``[out_features]``."""
        if x.dim() != 1:
            raise CudaQ6KError(f"gemv takes a 1-D vector, got shape {tuple(x.shape)}")
        return self.forward(x)


def main() -> int:
    """Self-check on cuda:0: GPU dequant is bit-exact to the CPU reference and the GEMV matches it."""
    import numpy as np

    from atlas.quant.k_quants import dequantize

    if not torch.cuda.is_available():
        print("ATLAS346_CUDA_Q6K_SKIP: no CUDA device on this machine")
        return 0
    rng = np.random.default_rng(346)
    out_f, in_f = 48, 512
    raw = rng.integers(0, 256, size=(out_f * (in_f // QK_K), Q6K_BLOCK_BYTES), dtype=np.uint8)
    raw[:, 208:210] = rng.uniform(0.001, 0.02, size=(raw.shape[0], 1)).astype("<f2").view(np.uint8)
    layer = Q6KLinear.from_bytes(raw.tobytes(), out_f, in_f, device="cuda:0")
    cpu_w = dequantize(raw.tobytes(), "Q6_K").reshape(out_f, in_f)
    gpu_w = layer.dequantize().cpu().numpy()
    x = rng.standard_normal(in_f).astype(np.float32)
    y_gpu = layer.gemv(torch.from_numpy(x)).cpu().numpy()
    y_cpu = cpu_w @ x
    checks = [
        ("GPU dequant bit-identical to CPU reference", np.array_equal(gpu_w.view(np.uint32), cpu_w.view(np.uint32))),
        ("GEMV within 1e-3 of CPU reference", float(np.max(np.abs(y_gpu - y_cpu))) < 1e-3),
        ("packed in VRAM at 210/1024 of float32", layer.packed_bytes * 1024 == layer.f32_bytes * 210),
    ]
    for name, ok in checks:
        print(f"  [{'PASS' if ok else 'FAIL'}] {name}")
    if not all(ok for _, ok in checks):
        print("ATLAS346_CUDA_Q6K_FAIL")
        return 1
    print(f"ATLAS346_CUDA_Q6K_OK {len(checks)}/{len(checks)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
