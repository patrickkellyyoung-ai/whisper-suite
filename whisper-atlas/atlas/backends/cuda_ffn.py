"""CUDA GeGLU & SwiGLU quantized FFN block over QuantLinear projections."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from atlas.backends.quant_linear import QuantLinear


class QuantizedFFN(nn.Module):
    """Quantized FFN block supporting SwiGLU (Llama/Qwen/DeepSeek) and GeGLU (Gemma4)."""

    def __init__(
        self,
        gate_proj: QuantLinear,
        up_proj: QuantLinear,
        down_proj: QuantLinear,
        activation: str = "swiglu",
    ) -> None:
        super().__init__()
        act = activation.lower()
        if act not in ("swiglu", "geglu"):
            raise ValueError(f"Unsupported activation: {activation}")
        self.gate_proj = gate_proj
        self.up_proj = up_proj
        self.down_proj = down_proj
        self.activation = act

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gate = self.gate_proj(x)
        up = self.up_proj(x)
        if self.activation == "swiglu":
            act = F.silu(gate) * up
        else:
            act = F.gelu(gate, approximate="tanh") * up
        return self.down_proj(act)
