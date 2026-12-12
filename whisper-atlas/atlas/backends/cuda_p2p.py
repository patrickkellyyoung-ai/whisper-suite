"""Multi-GPU CUDA device transfer and peer sync helper for Whisper ATLAS.

Transfers hidden states cleanly between `cuda:0` and `cuda:1` across
split-layer boundaries with proper stream synchronization.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict

import torch


def transfer_activation(
    tensor: torch.Tensor,
    dst_device: str | torch.device,
    non_blocking: bool = True,
    sync: bool = True,
) -> torch.Tensor:
    """Transfer an activation tensor to `dst_device` with safe stream sync."""
    dst = torch.device(dst_device)
    if tensor.device == dst:
        return tensor

    if tensor.device.type == "cuda" and sync:
        torch.cuda.current_stream(tensor.device).synchronize()

    out = tensor.to(device=dst, non_blocking=non_blocking)

    if dst.type == "cuda" and sync:
        torch.cuda.current_stream(dst).synchronize()

    return out


@dataclass
class MultiGPUPeerBridge:
    """Tracks cross-GPU activation handoffs and peer-access capability."""

    transfers: int = 0
    bytes_transferred: int = 0
    peer_access: Dict[str, bool] = field(default_factory=dict)

    def can_p2p(self, src_idx: int, dst_idx: int) -> bool:
        key = f"{src_idx}->{dst_idx}"
        if key not in self.peer_access:
            if src_idx == dst_idx:
                self.peer_access[key] = True
            elif torch.cuda.is_available() and torch.cuda.device_count() > max(src_idx, dst_idx):
                self.peer_access[key] = bool(
                    torch.cuda.can_device_access_peer(src_idx, dst_idx)
                )
            else:
                self.peer_access[key] = False
        return self.peer_access[key]

    def handoff(
        self,
        hidden_states: torch.Tensor,
        dst_device: str | torch.device,
        non_blocking: bool = True,
        sync: bool = True,
    ) -> torch.Tensor:
        out = transfer_activation(
            hidden_states, dst_device=dst_device, non_blocking=non_blocking, sync=sync
        )
        if hidden_states.device != out.device:
            self.transfers += 1
            self.bytes_transferred += int(hidden_states.numel() * hidden_states.element_size())
        return out


def main() -> int:
    assert torch.cuda.is_available(), "CUDA required"
    n_gpus = torch.cuda.device_count()
    assert n_gpus >= 2, f"Expected >=2 GPUs, found {n_gpus}"

    bridge = MultiGPUPeerBridge()
    x0 = torch.randn(2, 16, 128, dtype=torch.float16, device="cuda:0")
    x1 = bridge.handoff(x0, "cuda:1")
    assert x1.device == torch.device("cuda:1")
    assert torch.allclose(x0.cpu(), x1.cpu())

    x0_back = bridge.handoff(x1, "cuda:0")
    assert x0_back.device == torch.device("cuda:0")
    assert torch.allclose(x0, x0_back)
    assert bridge.transfers == 2
    print(
        f"P2P 0->1={bridge.can_p2p(0, 1)}, transfers={bridge.transfers}, "
        f"bytes={bridge.bytes_transferred}"
    )
    print("ATLAS-358 CUDA P2P PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
