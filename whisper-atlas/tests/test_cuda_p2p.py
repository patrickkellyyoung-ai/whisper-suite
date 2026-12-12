"""Tests for multi-GPU CUDA activation handoff (ATLAS-358)."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from atlas.backends.cuda_p2p import MultiGPUPeerBridge, transfer_activation


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.device_count() < 2,
    reason="Requires 2 CUDA GPUs",
)
def test_multi_gpu_activation_handoff_2x_rtx3050() -> None:
    bridge = MultiGPUPeerBridge()
    x0 = torch.randn(4, 32, 256, dtype=torch.float16, device="cuda:0")
    x1 = bridge.handoff(x0, "cuda:1")
    assert x1.device == torch.device("cuda:1")
    assert torch.allclose(x0.cpu(), x1.cpu())

    x0_ret = transfer_activation(x1, "cuda:0")
    assert x0_ret.device == torch.device("cuda:0")
    assert torch.allclose(x0, x0_ret)
    assert bridge.transfers == 1
    assert bridge.bytes_transferred == x0.numel() * x0.element_size()
