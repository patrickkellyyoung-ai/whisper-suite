"""Linear / Gated DeltaNet hybrid layer support (Qwen3.5/3.8)."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class GatedDeltaNetLayer(nn.Module):
    """Recurrent/full-sequence gated linear attention layer."""

    def __init__(self, hidden_dim: int) -> None:
        super().__init__()
        self.hidden_dim = hidden_dim
        self.q_proj = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.k_proj = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.v_proj = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.decay_proj = nn.Linear(hidden_dim, 1, bias=True)
        self.o_proj = nn.Linear(hidden_dim, hidden_dim, bias=False)

    def forward_recurrent(
        self,
        x: torch.Tensor,
        state: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Step-by-step recurrent state update: S_t = alpha_t * S_{t-1} + k_t^T v_t."""
        bsz, seq_len, d = x.shape
        if state is None:
            state = torch.zeros(bsz, d, d, device=x.device, dtype=x.dtype)

        q = F.silu(self.q_proj(x))
        k = F.silu(self.k_proj(x))
        v = self.v_proj(x)
        alpha = torch.sigmoid(self.decay_proj(x))  # (bsz, seq_len, 1)

        outs = []
        s = state
        for t in range(seq_len):
            a_t = alpha[:, t : t + 1, :]  # (bsz, 1, 1)
            k_t = k[:, t, :].unsqueeze(-1)  # (bsz, d, 1)
            v_t = v[:, t, :].unsqueeze(-2)  # (bsz, 1, d)
            s = a_t * s + torch.bmm(k_t, v_t)
            y_t = torch.bmm(q[:, t, :].unsqueeze(-2), s).squeeze(-2)
            outs.append(y_t)

        y = torch.stack(outs, dim=1)
        return self.o_proj(y), s

    def forward_sequence(self, x: torch.Tensor) -> torch.Tensor:
        """Full-sequence gated linear attention form."""
        bsz, seq_len, d = x.shape
        q = F.silu(self.q_proj(x))
        k = F.silu(self.k_proj(x))
        v = self.v_proj(x)
        alpha = torch.sigmoid(self.decay_proj(x)).squeeze(-1)  # (bsz, seq_len)

        # Build causal decay matrix M[t, j] = prod_{u=j+1..t} alpha[u] for j <= t
        log_a = torch.log(torch.clamp(alpha, min=1e-7))
        cum_log_a = torch.cumsum(log_a, dim=-1)
        decay = torch.exp(cum_log_a.unsqueeze(-1) - cum_log_a.unsqueeze(-2))
        causal = torch.tril(torch.ones(seq_len, seq_len, device=x.device, dtype=torch.bool))
        decay = decay.masked_fill(~causal.unsqueeze(0), 0.0)

        qk = torch.bmm(q, k.transpose(-2, -1)) * decay
        y = torch.bmm(qk, v)
        return self.o_proj(y)
