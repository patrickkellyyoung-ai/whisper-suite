"""Tests for Hybrid GPU/CPU MoE Expert Dispatcher (SILICON-069)."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from atlas.silicon.moe_hybrid import HybridMoEDispatcher


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA GPU required")
def test_hybrid_moe_vram_hits_pinned_ram_offload_and_parity() -> None:
    torch.manual_seed(7)
    dispatcher = HybridMoEDispatcher(vram_budget_experts=2, device="cuda:0")

    d_model, d_ff = 32, 64
    experts = {}
    for eid in range(4):
        wg = torch.randn(d_ff, d_model, dtype=torch.float16)
        wu = torch.randn(d_ff, d_model, dtype=torch.float16)
        wd = torch.randn(d_model, d_ff, dtype=torch.float16)
        experts[eid] = (wg, wu, wd)
        dispatcher.register_expert(eid, wg, wu, wd, hot=(eid < 2))

    x = torch.randn(2, d_model, dtype=torch.float16)
    idx = torch.tensor([[0, 2], [1, 3]], dtype=torch.long)
    wts = torch.tensor([[0.75, 0.25], [0.4, 0.6]], dtype=torch.float16)

    gpu_out = dispatcher.dispatch(x, idx, wts).cpu()

    # Reference CPU computation
    ref_out = torch.zeros_like(x)
    for t in range(2):
        for s in range(2):
            eid = int(idx[t, s].item())
            wg, wu, wd = experts[eid]
            h = F.silu(x[t : t + 1] @ wg.T) * (x[t : t + 1] @ wu.T)
            ref_out[t : t + 1] += wts[t, s] * (h @ wd.T)

    assert torch.allclose(gpu_out, ref_out, atol=5e-2, rtol=5e-2)
    assert dispatcher.stats.vram_hits >= 1
    assert dispatcher.stats.ram_misses >= 2
    assert dispatcher.stats.evictions >= 1
