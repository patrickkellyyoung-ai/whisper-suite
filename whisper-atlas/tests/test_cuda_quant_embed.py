"""ATLAS-355: Test CUDA quantized embedding row-wise lookup on cuda:0."""

from __future__ import annotations

import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from atlas.backends.cuda_quant_embed import CudaQuantEmbedding


def main() -> int:
    assert torch.cuda.is_available(), "CUDA required"
    dev = torch.device("cuda:0")

    vocab_size, hidden_size = 16, 64
    nb = hidden_size // 32
    packed = torch.zeros((vocab_size, nb * 34), device=dev, dtype=torch.uint8)
    for v in range(vocab_size):
        for b in range(nb):
            off = b * 34
            packed[v, off : off + 2] = torch.tensor([0x00, 0x38], device=dev, dtype=torch.uint8)  # 0.5
            packed[v, off + 2 : off + 34] = ((v + b) % 15) + 1

    emb = CudaQuantEmbedding(packed, vocab_size, hidden_size, dtype="Q8_0")
    ids = torch.tensor([[1, 5, 12]], device=dev, dtype=torch.long)
    out = emb.lookup(ids)
    assert out.shape == (1, 3, hidden_size)

    full = emb.lookup(torch.arange(vocab_size, device=dev, dtype=torch.long))
    ref = full[ids]
    max_diff = float((out - ref).abs().max().item())
    assert max_diff < 1e-4, f"max_diff={max_diff} >= 1e-4"

    print(f"ATLAS-355 PASS: CUDA quantized embedding lookup matched full table (max_diff={max_diff:.2e}) on cuda:0.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
