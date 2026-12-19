"""Whisper ATLAS v2.0 Pure Silicon — Raw GGUF Packed-Block GPU Uploader.

Uploads raw quantized GGUF tensor blocks directly to GPU memory as `torch.uint8`
without CPU dequantization.
"""
from __future__ import annotations

from dataclasses import dataclass
import torch


@dataclass
class GpuQuantTensor:
    name: str
    qtype: str
    shape: tuple[int, ...]
    device_data: torch.Tensor
    num_bytes: int


def upload_packed_blocks(
    name: str,
    qtype: str,
    shape: tuple[int, ...],
    raw_bytes: bytes | bytearray | memoryview | torch.Tensor,
    device: str | torch.device = "cuda:0",
) -> GpuQuantTensor:
    """Upload raw packed GGUF blocks directly to `device` with zero CPU dequantization."""
    if isinstance(raw_bytes, torch.Tensor):
        cpu_u8 = raw_bytes.contiguous().view(torch.uint8)
    else:
        cpu_u8 = torch.frombuffer(bytearray(raw_bytes), dtype=torch.uint8)
    target = torch.device(device if (torch.cuda.is_available() or str(device) == "cpu") else "cpu")
    dev_tensor = cpu_u8.to(target, non_blocking=False)
    return GpuQuantTensor(
        name=name,
        qtype=qtype.lower(),
        shape=tuple(shape),
        device_data=dev_tensor,
        num_bytes=dev_tensor.numel(),
    )
