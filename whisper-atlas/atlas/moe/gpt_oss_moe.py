"""ATLAS-377: GPT-OSS 32-expert biased-gate MoE adapter."""

from __future__ import annotations

import torch
import torch.nn.functional as F


class GptOssMoE:
    """32-expert biased-gate MoE with router bias and expert projection biases."""

    def __init__(
        self,
        router_weight: torch.Tensor,   # [32, hidden]
        router_bias: torch.Tensor,     # [32]
        gate_exps: torch.Tensor,       # [32, inter, hidden]
        up_exps: torch.Tensor,         # [32, inter, hidden]
        down_exps: torch.Tensor,       # [32, hidden, inter]
        down_bias: torch.Tensor,       # [32, hidden]
        top_k: int = 4,
    ) -> None:
        self.router_weight = router_weight
        self.router_bias = router_bias
        self.gate_exps = gate_exps
        self.up_exps = up_exps
        self.down_exps = down_exps
        self.down_bias = down_bias
        self.top_k = top_k

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        logits = torch.matmul(x, self.router_weight.t()) + self.router_bias
        probs = torch.softmax(logits, dim=-1)
        topk_w, topk_idx = torch.topk(probs, k=self.top_k, dim=-1)
        topk_w = topk_w / topk_w.sum(dim=-1, keepdim=True)

        out = torch.zeros_like(x)
        for t in range(x.shape[0]):
            xt = x[t]
            acc = torch.zeros_like(xt)
            for k_i in range(self.top_k):
                eid = int(topk_idx[t, k_i].item())
                w = topk_w[t, k_i]
                g = F.silu(torch.matmul(self.gate_exps[eid], xt))
                u = torch.matmul(self.up_exps[eid], xt)
                y = torch.matmul(self.down_exps[eid], g * u) + self.down_bias[eid]
                acc = acc + w * y
            out[t] = acc
        return out
