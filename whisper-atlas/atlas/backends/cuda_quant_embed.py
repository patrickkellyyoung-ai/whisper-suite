"""ATLAS-355: CUDA quantized embedding table (row-wise on-GPU lookup)."""

from __future__ import annotations

import torch

from atlas.backends.cuda_iq4_nl import IQ4_NL_BLOCK_BYTES, QK_IQ4_NL, dequantize_iq4_nl_cuda


class CudaQuantEmbedding:
    """Keeps quantized embedding weights packed in VRAM and dequantizes only active token IDs."""

    def __init__(self, packed_weight: torch.Tensor, vocab_size: int, hidden_size: int, dtype: str = "Q8_0") -> None:
        assert packed_weight.is_cuda, "packed_weight must be on CUDA"
        self.packed_weight = packed_weight
        self.vocab_size = vocab_size
        self.hidden_size = hidden_size
        self.dtype = dtype.upper()

    def lookup(self, token_ids: torch.Tensor) -> torch.Tensor:
        """Dequantize only the rows corresponding to `token_ids` on GPU."""
        flat_ids = token_ids.reshape(-1).to(device=self.packed_weight.device, dtype=torch.long)
        selected = self.packed_weight.index_select(0, flat_ids)

        if self.dtype == "BF16":
            out = selected.view(torch.bfloat16).to(torch.float32)
        elif self.dtype == "Q8_0":
            assert self.hidden_size % 32 == 0
            nb = self.hidden_size // 32
            blocks = selected.view(flat_ids.numel() * nb, 34)
            d = blocks[:, 0:2].contiguous().view(torch.float16).to(torch.float32)
            qs = blocks[:, 2:34].view(torch.int8).to(torch.float32)
            out = (qs * d).view(flat_ids.numel(), self.hidden_size)
        elif self.dtype == "IQ4_NL":
            assert self.hidden_size % QK_IQ4_NL == 0
            out = dequantize_iq4_nl_cuda(selected, flat_ids.numel(), self.hidden_size)
        else:
            raise ValueError(f"Unsupported quantized embedding dtype: {self.dtype}")

        return out.view(*token_ids.shape, self.hidden_size)
