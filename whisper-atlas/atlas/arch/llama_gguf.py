"""ATLAS-384: Llama-GGUF & Llama-MoE architecture plugin (whisper-v2/v3)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict

import torch
import torch.nn.functional as F


@dataclass
class LlamaGgufConfig:
    hidden_size: int
    n_layers: int
    n_experts: int = 0  # 0 = dense, 8 = Llama-MoE
    top_k: int = 2
    rms_norm_eps: float = 1e-5


class LlamaGgufPlugin:
    """Architecture plugin reading GGUF `blk.*` tensors for dense Llama and 8-expert Llama-MoE."""

    def __init__(self, cfg: LlamaGgufConfig, tensors: Dict[str, torch.Tensor]) -> None:
        self.cfg = cfg
        self.tensors = tensors

    def forward_block(self, layer_idx: int, x: torch.Tensor) -> torch.Tensor:
        prefix = f"blk.{layer_idx}"
        # RMSNorm
        norm_w = self.tensors[f"{prefix}.ffn_norm.weight"]
        rms = torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.cfg.rms_norm_eps)
        h = x * rms * norm_w

        if self.cfg.n_experts > 0 and f"{prefix}.ffn_gate_inp.weight" in self.tensors:
            router_w = self.tensors[f"{prefix}.ffn_gate_inp.weight"]  # [E, H]
            gate_exps = self.tensors[f"{prefix}.ffn_gate_exps.weight"]  # [E, I, H]
            up_exps = self.tensors[f"{prefix}.ffn_up_exps.weight"]      # [E, I, H]
            down_exps = self.tensors[f"{prefix}.ffn_down_exps.weight"]  # [E, H, I]

            probs = torch.softmax(torch.matmul(h, router_w.t()), dim=-1)
            topk_w, topk_idx = torch.topk(probs, k=self.cfg.top_k, dim=-1)
            topk_w = topk_w / topk_w.sum(dim=-1, keepdim=True)

            mlp_out = torch.zeros_like(h)
            for t in range(h.shape[0]):
                ht = h[t]
                acc = torch.zeros_like(ht)
                for k_i in range(self.cfg.top_k):
                    eid = int(topk_idx[t, k_i].item())
                    g = F.silu(torch.matmul(gate_exps[eid], ht))
                    u = torch.matmul(up_exps[eid], ht)
                    acc = acc + topk_w[t, k_i] * torch.matmul(down_exps[eid], g * u)
                mlp_out[t] = acc
            return x + mlp_out

        # Dense SwiGLU
        w_gate = self.tensors[f"{prefix}.ffn_gate.weight"]
        w_up = self.tensors[f"{prefix}.ffn_up.weight"]
        w_down = self.tensors[f"{prefix}.ffn_down.weight"]
        g = F.silu(torch.matmul(h, w_gate.t()))
        u = torch.matmul(h, w_up.t())
        return x + torch.matmul(g * u, w_down.t())
