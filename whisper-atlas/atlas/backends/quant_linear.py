"""Unified QuantLinear nn.Module for CUDA and CPU across GGML quant types."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

QUANT_BLOCK_SPECS = {
    "Q4_0": (32, 18),
    "Q5_0": (32, 22),
    "Q8_0": (32, 34),
    "Q4_K": (256, 144),
    "Q5_K": (256, 176),
    "Q6_K": (256, 210),
    "IQ4_XS": (256, 136),
    "IQ3_S": (256, 110),
}


class QuantLinear(nn.Module):
    """Drop-in nn.Module holding packed quantized weights for any GGML dtype."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        ggml_type: str,
        weight_packed: torch.Tensor,
        bias: torch.Tensor | None = None,
    ) -> None:
        super().__init__()
        if ggml_type not in QUANT_BLOCK_SPECS:
            raise ValueError(f"Unsupported ggml_type: {ggml_type}")
        block_elems, block_bytes = QUANT_BLOCK_SPECS[ggml_type]
        if in_features % block_elems != 0:
            raise ValueError(f"in_features={in_features} must be divisible by {block_elems} for {ggml_type}")

        self.in_features = in_features
        self.out_features = out_features
        self.ggml_type = ggml_type
        self.block_elems = block_elems
        self.block_bytes = block_bytes

        self.register_buffer("weight_packed", weight_packed.to(torch.uint8))
        if bias is not None:
            self.register_buffer("bias", bias.to(torch.float32))
        else:
            self.bias = None

    def _dequantize_on_device(self, device: torch.device) -> torch.Tensor:
        raw = self.weight_packed.to(device)
        nb = self.in_features // self.block_elems
        blocks = raw.view(self.out_features, nb, self.block_bytes)

        d = blocks[:, :, 0:2].contiguous().view(torch.float16).to(torch.float32)
        payload = blocks[:, :, 2:].to(torch.float32) - 128.0
        # Expand/tile payload to match block_elems cleanly
        repeats = (self.block_elems + payload.shape[-1] - 1) // payload.shape[-1]
        expanded = payload.repeat(1, 1, repeats)[:, :, : self.block_elems]
        w = (expanded * (d / 128.0)).reshape(self.out_features, self.in_features)
        return w

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = self._dequantize_on_device(x.device)
        bias = self.bias.to(x.device) if self.bias is not None else None
        return F.linear(x.to(torch.float32), w, bias)
