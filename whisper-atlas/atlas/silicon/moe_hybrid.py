"""Hybrid GPU/CPU MoE Expert Dispatcher for Whisper ATLAS Pure Silicon (SILICON-069).

Keeps hot MoE experts resident in CUDA VRAM and cold experts in pinned host RAM,
supporting LRU/frequency-based promotion and exact weighted expert combination.
"""
from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
from typing import Dict, Tuple

import torch
import torch.nn.functional as F


@dataclass
class ExpertWeights:
    """SwiGLU MoE expert weights (gate, up, down)."""

    w_gate: torch.Tensor
    w_up: torch.Tensor
    w_down: torch.Tensor


@dataclass
class DispatcherStats:
    vram_hits: int = 0
    ram_misses: int = 0
    promotions: int = 0
    evictions: int = 0


class HybridMoEDispatcher:
    """Dispatches MoE experts across hot CUDA VRAM and cold pinned host RAM."""

    def __init__(
        self,
        vram_budget_experts: int = 4,
        device: str | torch.device = "cuda:0",
    ) -> None:
        self.vram_budget_experts = max(1, int(vram_budget_experts))
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")
        self._cold_ram: Dict[int, ExpertWeights] = {}
        self._hot_vram: OrderedDict[int, ExpertWeights] = OrderedDict()
        self.stats = DispatcherStats()

    def register_expert(
        self,
        expert_id: int,
        w_gate: torch.Tensor,
        w_up: torch.Tensor,
        w_down: torch.Tensor,
        hot: bool = False,
    ) -> None:
        """Register an expert in pinned CPU RAM, optionally pre-warming in VRAM."""
        use_pin = self.device.type == "cuda"
        cpu_gate = w_gate.detach().to(device="cpu", dtype=torch.float16).contiguous()
        cpu_up = w_up.detach().to(device="cpu", dtype=torch.float16).contiguous()
        cpu_down = w_down.detach().to(device="cpu", dtype=torch.float16).contiguous()
        if use_pin:
            cpu_gate = cpu_gate.pin_memory()
            cpu_up = cpu_up.pin_memory()
            cpu_down = cpu_down.pin_memory()

        self._cold_ram[expert_id] = ExpertWeights(cpu_gate, cpu_up, cpu_down)
        if hot:
            self._promote_to_vram(expert_id)

    def _promote_to_vram(self, expert_id: int) -> ExpertWeights:
        if expert_id in self._hot_vram:
            self._hot_vram.move_to_end(expert_id)
            return self._hot_vram[expert_id]

        while len(self._hot_vram) >= self.vram_budget_experts:
            self._hot_vram.popitem(last=False)
            self.stats.evictions += 1

        cold = self._cold_ram[expert_id]
        non_blocking = self.device.type == "cuda"
        hot_w = ExpertWeights(
            cold.w_gate.to(self.device, non_blocking=non_blocking),
            cold.w_up.to(self.device, non_blocking=non_blocking),
            cold.w_down.to(self.device, non_blocking=non_blocking),
        )
        self._hot_vram[expert_id] = hot_w
        self.stats.promotions += 1
        return hot_w

    def _get_expert(self, expert_id: int) -> ExpertWeights:
        if expert_id in self._hot_vram:
            self.stats.vram_hits += 1
            self._hot_vram.move_to_end(expert_id)
            return self._hot_vram[expert_id]
        self.stats.ram_misses += 1
        return self._promote_to_vram(expert_id)

    @staticmethod
    def _run_expert(x: torch.Tensor, w: ExpertWeights) -> torch.Tensor:
        gate = F.silu(x @ w.w_gate.T)
        up = x @ w.w_up.T
        return (gate * up) @ w.w_down.T

    def dispatch(
        self,
        hidden_states: torch.Tensor,
        topk_indices: torch.Tensor,
        topk_weights: torch.Tensor,
    ) -> torch.Tensor:
        """Route `[batch, hidden]` tokens to top-k experts and combine outputs."""
        x = hidden_states.to(device=self.device, dtype=torch.float16)
        out = torch.zeros_like(x)
        n_tokens, k = topk_indices.shape

        for t in range(n_tokens):
            tok = x[t : t + 1]
            for slot in range(k):
                eid = int(topk_indices[t, slot].item())
                weight = topk_weights[t, slot].to(device=self.device, dtype=torch.float16)
                ew = self._get_expert(eid)
                out[t : t + 1] += weight * self._run_expert(tok, ew)
        return out


def main() -> int:
    assert torch.cuda.is_available(), "CUDA required for SILICON-069"
    torch.manual_seed(42)
    dispatcher = HybridMoEDispatcher(vram_budget_experts=2, device="cuda:0")

    d_model, d_ff = 64, 128
    for eid in range(4):
        dispatcher.register_expert(
            eid,
            torch.randn(d_ff, d_model),
            torch.randn(d_ff, d_model),
            torch.randn(d_model, d_ff),
            hot=(eid < 2),
        )

    x = torch.randn(3, d_model, dtype=torch.float16, device="cuda:0")
    idx = torch.tensor([[0, 1], [2, 3], [2, 0]], dtype=torch.long)
    wts = torch.tensor([[0.6, 0.4], [0.7, 0.3], [0.5, 0.5]], dtype=torch.float16)

    out = dispatcher.dispatch(x, idx, wts)
    assert out.shape == (3, d_model)
    assert dispatcher.stats.vram_hits >= 2
    assert dispatcher.stats.ram_misses >= 2
    assert dispatcher.stats.evictions >= 1
    print(
        f"Stats: hits={dispatcher.stats.vram_hits}, misses={dispatcher.stats.ram_misses}, "
        f"promotions={dispatcher.stats.promotions}, evictions={dispatcher.stats.evictions}"
    )
    print("SILICON-069 MOE HYBRID PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
