"""ATLAS-374: Qwen3.5/Qwen4 256-expert fine-grained MoE adapter."""

from __future__ import annotations

import torch
import torch.nn.functional as F


class QwenFineMoE:
    """256-expert fine-grained MoE (top-8 routed + shared expert) with stacked GGUF tensors."""

    def __init__(
        self,
        router_weight: torch.Tensor,      # [256, hidden]
        gate_exps: torch.Tensor,          # [256, inter, hidden]
        up_exps: torch.Tensor,            # [256, inter, hidden]
        down_exps: torch.Tensor,          # [256, hidden, inter]
        shared_gate: torch.Tensor,        # [shared_inter, hidden]
        shared_up: torch.Tensor,          # [shared_inter, hidden]
        shared_down: torch.Tensor,        # [hidden, shared_inter]
        shared_router_gate: torch.Tensor, # [hidden]
        top_k: int = 8,
    ) -> None:
        self.router_weight = router_weight
        self.gate_exps = gate_exps
        self.up_exps = up_exps
        self.down_exps = down_exps
        self.shared_gate = shared_gate
        self.shared_up = shared_up
        self.shared_down = shared_down
        self.shared_router_gate = shared_router_gate
        self.top_k = top_k

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass for `x` of shape `[tokens, hidden]`."""
        logits = torch.matmul(x, self.router_weight.t())  # [T, 256]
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
                acc = acc + w * torch.matmul(self.down_exps[eid], g * u)
            out[t] = acc

        # Shared expert with sigmoid gate
        s_gate_val = torch.sigmoid(torch.matmul(x, self.shared_router_gate)).unsqueeze(-1)
        sg = F.silu(torch.matmul(x, self.shared_gate.t()))
        su = torch.matmul(x, self.shared_up.t())
        shared_out = torch.matmul(sg * su, self.shared_down.t())
        return out + s_gate_val * shared_out
