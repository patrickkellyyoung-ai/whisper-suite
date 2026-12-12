"""Pack selected tokens into one batch per expert, then weighted scatter-add."""
from __future__ import annotations

import sys
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Sequence

import torch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

Expert = Callable[[torch.Tensor], torch.Tensor]


@dataclass(frozen=True)
class PackedTokens:
    tokens: torch.Tensor
    token_indices: torch.Tensor
    expert_indices: torch.Tensor
    weights: torch.Tensor
    offsets: torch.Tensor
    original_shape: tuple[int, ...]


def group_tokens(hidden: torch.Tensor, indices: torch.Tensor, weights: torch.Tensor,
                 num_experts: int) -> PackedTokens:
    """Stable expert-major permutation; tokens selected k times occur k times."""
    if isinstance(num_experts, bool) or not isinstance(num_experts, int) or num_experts < 1:
        raise ValueError("num_experts must be a positive integer")
    if not isinstance(hidden, torch.Tensor) or not hidden.is_floating_point() or hidden.ndim < 2:
        raise TypeError("hidden must be a floating-point tensor with token and feature dimensions")
    if not isinstance(indices, torch.Tensor) or indices.dtype != torch.int64:
        raise TypeError("expert indices must be an int64 tensor")
    if not isinstance(weights, torch.Tensor) or not weights.is_floating_point():
        raise TypeError("routing weights must be a floating-point tensor")
    if indices.ndim != hidden.ndim or indices.shape[:-1] != hidden.shape[:-1] or indices.shape[-1] < 1:
        raise ValueError("indices must match hidden token dimensions and have a non-empty top-k axis")
    if weights.shape != indices.shape:
        raise ValueError("routing weights must match expert indices")
    if indices.device != hidden.device or weights.device != hidden.device:
        raise ValueError("hidden, expert indices and weights must share a device")
    if hidden.shape[-1] < 1:
        raise ValueError("hidden feature dimension must be positive")
    if not torch.isfinite(hidden).all() or not torch.isfinite(weights).all():
        raise ValueError("hidden and routing weights must be finite")
    if (weights < 0).any():
        raise ValueError("routing weights cannot be negative")
    if ((indices < 0) | (indices >= num_experts)).any():
        raise ValueError("selected expert index is out of bounds")
    flat_ids = indices.reshape(-1)
    order = torch.argsort(flat_ids, stable=True)
    token_ids = torch.div(order, indices.shape[-1], rounding_mode="floor")
    sorted_ids = flat_ids.index_select(0, order)
    counts = torch.bincount(sorted_ids, minlength=num_experts)
    offsets = torch.cat((counts.new_zeros(1), counts.cumsum(0)))
    return PackedTokens(
        hidden.reshape(-1, hidden.shape[-1]).index_select(0, token_ids),
        token_ids, sorted_ids, weights.reshape(-1).index_select(0, order), offsets,
        tuple(hidden.shape),
    )


def scatter_outputs(outputs: torch.Tensor, packed: PackedTokens) -> torch.Tensor:
    """Inverse token scatter, adding each selected expert's weighted contribution."""
    if not isinstance(outputs, torch.Tensor) or outputs.shape != packed.tokens.shape:
        raise ValueError("expert outputs must match packed token shape")
    if outputs.device != packed.tokens.device or outputs.dtype != packed.tokens.dtype:
        raise ValueError("expert outputs must preserve hidden dtype and device")
    if not torch.isfinite(outputs).all():
        raise ValueError("expert outputs must be finite")
    token_count = math.prod(packed.original_shape[:-1])
    accumulation_dtype = torch.float32 if outputs.dtype in (torch.float16, torch.bfloat16) else outputs.dtype
    result = torch.zeros((token_count, outputs.shape[-1]),
                         dtype=accumulation_dtype, device=outputs.device)
    weighted = outputs.to(accumulation_dtype) * packed.weights.to(accumulation_dtype).unsqueeze(-1)
    if not torch.isfinite(weighted).all():
        raise ValueError("weighted expert outputs overflowed")
    result.index_add_(0, packed.token_indices, weighted)
    if not torch.isfinite(result).all():
        raise ValueError("combined expert outputs overflowed")
    result = result.to(outputs.dtype)
    if not torch.isfinite(result).all():
        raise ValueError("combined expert outputs overflowed hidden dtype")
    return result.reshape(packed.original_shape)


def dispatch_tokens(hidden: torch.Tensor, indices: torch.Tensor, weights: torch.Tensor,
                    experts: Sequence[Expert]) -> torch.Tensor:
    """Run each active expert exactly once on its gathered token batch."""
    if not experts or any(not callable(expert) for expert in experts):
        raise ValueError("experts must be a non-empty sequence of callables")
    packed = group_tokens(hidden, indices, weights, len(experts))
    boundaries = packed.offsets.tolist()
    pieces: list[torch.Tensor] = []
    for expert_id, (start, end) in enumerate(zip(boundaries, boundaries[1:])):
        if start == end:
            continue
        output = experts[expert_id](packed.tokens[start:end])
        if not isinstance(output, torch.Tensor) or output.shape != packed.tokens[start:end].shape:
            raise ValueError(f"expert {expert_id} output must preserve token and feature dimensions")
        if output.device != hidden.device or output.dtype != hidden.dtype:
            raise ValueError(f"expert {expert_id} output must preserve hidden dtype and device")
        pieces.append(output)
    outputs = torch.cat(pieces, dim=0) if pieces else packed.tokens
    return scatter_outputs(outputs, packed)


def main() -> None:
    import unittest

    suite = unittest.defaultTestLoader.discover(str(ROOT / "tests"), pattern="test_moe_dispatch.py")
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    if not result.wasSuccessful():
        raise SystemExit(1)
    print("ATLAS368_MOE_DISPATCH_OK")


if __name__ == "__main__":
    main()
