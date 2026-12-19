"""Whisper ATLAS v2.0 Pure Silicon — Multi-GPU Peer-to-Peer & Staged Activation Transfer.

Supports direct P2P or pinned-host staged activation transfers between `cuda:0` and `cuda:1`
using `atlas.silicon.nvrtc_driver.get_driver()` with zero llama.cpp dependency.
"""
from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Optional

import torch

from atlas.silicon.nvrtc_driver import get_driver


@dataclass
class TransferStats:
    src_device: str
    dst_device: str
    num_bytes: int
    mode: str
    elapsed_ms: float


def can_access_peer(src_idx: int, dst_idx: int) -> bool:
    if not torch.cuda.is_available() or torch.cuda.device_count() < 2:
        return False
    try:
        return bool(torch.cuda.can_device_access_peer(src_idx, dst_idx))
    except Exception:
        return False


def transfer_activation(
    tensor: torch.Tensor,
    dst_device: str | torch.device,
    *,
    non_blocking: bool = True,
    use_staged_host: Optional[bool] = None,
) -> tuple[torch.Tensor, TransferStats]:
    """Transfer an activation tensor between devices (P2P if available, else staged host)."""
    _ = get_driver()
    dst = torch.device(dst_device)
    src = tensor.device
    num_bytes = tensor.numel() * tensor.element_size()

    if src == dst:
        return tensor, TransferStats(str(src), str(dst), num_bytes, "same_device", 0.0)

    t0 = time.perf_counter()
    if src.type == "cuda" and dst.type == "cuda":
        src_idx = src.index or 0
        dst_idx = dst.index or 0
        p2p_ok = can_access_peer(src_idx, dst_idx) if use_staged_host is None else (not use_staged_host)
        if p2p_ok:
            out = tensor.to(dst, non_blocking=non_blocking)
            torch.cuda.synchronize(dst)
            mode = "p2p"
        else:
            host_buf = tensor.to("cpu", non_blocking=False)
            out = host_buf.to(dst, non_blocking=non_blocking)
            torch.cuda.synchronize(dst)
            mode = "staged_host"
    else:
        out = tensor.to(dst, non_blocking=non_blocking)
        if dst.type == "cuda":
            torch.cuda.synchronize(dst)
        mode = "direct_copy"

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return out, TransferStats(str(src), str(dst), num_bytes, mode, elapsed_ms)


def roundtrip_activation(tensor: torch.Tensor, peer_device: str | torch.device) -> tuple[torch.Tensor, list[TransferStats]]:
    """Transfer activation to peer_device and back to original device."""
    fwd, s1 = transfer_activation(tensor, peer_device)
    back, s2 = transfer_activation(fwd, tensor.device)
    return back, [s1, s2]
