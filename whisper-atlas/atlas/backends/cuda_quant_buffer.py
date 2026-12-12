"""Packed GPU quantized tensor buffer container for Whisper ATLAS.

Stores raw packed GGUF uint8 blocks directly in CUDA VRAM (no FP32/FP16
expansion on load) with exact byte accounting.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Optional, Tuple

import torch


@dataclass
class CudaQuantBuffer:
    """Raw packed uint8 quantized weight buffer resident in CUDA VRAM."""

    name: str
    quant_type: str
    logical_shape: Tuple[int, ...]
    data: torch.Tensor
    block_size: int = 256

    def __post_init__(self) -> None:
        if self.data.dtype != torch.uint8:
            raise TypeError(f"Expected torch.uint8 packed data, got {self.data.dtype}")
        if not self.data.is_contiguous():
            self.data = self.data.contiguous()

    @classmethod
    def from_packed_bytes(
        cls,
        name: str,
        quant_type: str,
        logical_shape: Tuple[int, ...],
        raw_bytes: bytes | bytearray | torch.Tensor,
        device: str | torch.device = "cuda:0",
        block_size: int = 256,
    ) -> "CudaQuantBuffer":
        """Allocate a packed uint8 buffer directly on the target CUDA device."""
        if isinstance(raw_bytes, torch.Tensor):
            tensor = raw_bytes.to(dtype=torch.uint8, device=device, non_blocking=False).contiguous()
        else:
            cpu_u8 = torch.frombuffer(bytearray(raw_bytes), dtype=torch.uint8)
            tensor = cpu_u8.to(device=device)
        return cls(
            name=name,
            quant_type=quant_type,
            logical_shape=tuple(logical_shape),
            data=tensor,
            block_size=block_size,
        )

    @property
    def device(self) -> torch.device:
        return self.data.device

    @property
    def n_elements(self) -> int:
        n = 1
        for dim in self.logical_shape:
            n *= int(dim)
        return n

    @property
    def packed_bytes(self) -> int:
        return int(self.data.numel() * self.data.element_size())

    @property
    def fp16_equivalent_bytes(self) -> int:
        return self.n_elements * 2

    @property
    def vram_saved_bytes(self) -> int:
        return max(0, self.fp16_equivalent_bytes - self.packed_bytes)

    @property
    def compression_ratio(self) -> float:
        if self.packed_bytes <= 0:
            return 0.0
        return self.fp16_equivalent_bytes / self.packed_bytes


@dataclass
class CudaQuantBufferPool:
    """Tracks byte accounting across a collection of packed GPU quant buffers."""

    buffers: Dict[str, CudaQuantBuffer] = field(default_factory=dict)

    def add(self, buf: CudaQuantBuffer) -> None:
        self.buffers[buf.name] = buf

    def get(self, name: str) -> Optional[CudaQuantBuffer]:
        return self.buffers.get(name)

    def remove(self, name: str) -> Optional[CudaQuantBuffer]:
        return self.buffers.pop(name, None)

    @property
    def total_packed_bytes(self) -> int:
        return sum(b.packed_bytes for b in self.buffers.values())

    @property
    def total_fp16_bytes(self) -> int:
        return sum(b.fp16_equivalent_bytes for b in self.buffers.values())

    @property
    def total_saved_bytes(self) -> int:
        return sum(b.vram_saved_bytes for b in self.buffers.values())

    @property
    def overall_compression_ratio(self) -> float:
        packed = self.total_packed_bytes
        return (self.total_fp16_bytes / packed) if packed > 0 else 0.0


def main() -> int:
    assert torch.cuda.is_available(), "CUDA required for CudaQuantBuffer self-test"
    device = torch.device("cuda:0")
    shape = (4096, 4096)  # 16,777,216 elements -> 32 MiB in FP16
    # Q4_K is ~4.5 bits/weight (~0.5625 bytes/elem) -> ~9.4 MiB (~3.55x)
    # IQ2_XS is ~2.3125 bits/weight -> ~4.85 MiB (~6.9x)
    q4_bytes = torch.randint(0, 256, (int(4096 * 4096 * 0.5),), dtype=torch.uint8)
    buf = CudaQuantBuffer.from_packed_bytes(
        name="blk.0.attn_q.weight",
        quant_type="Q4_K",
        logical_shape=shape,
        raw_bytes=q4_bytes,
        device=device,
    )
    assert buf.data.device.type == "cuda"
    assert buf.data.dtype == torch.uint8
    assert 3.9 <= buf.compression_ratio <= 8.1, f"Unexpected ratio: {buf.compression_ratio}"

    pool = CudaQuantBufferPool()
    pool.add(buf)
    print(
        f"Packed={pool.total_packed_bytes / (1024**2):.2f} MiB vs "
        f"FP16={pool.total_fp16_bytes / (1024**2):.2f} MiB "
        f"({pool.overall_compression_ratio:.2f}x)"
    )
    print("ATLAS-343 CUDA QUANT BUFFER PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
