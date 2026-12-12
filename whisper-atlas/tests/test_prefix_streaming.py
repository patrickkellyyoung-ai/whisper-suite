"""ATLAS-417: Multi-turn prefix-cached streaming integration test."""

from __future__ import annotations

import hashlib
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


class PrefixKvCache:
    """Simple block-hashed prefix KV cache (block_size tokens per block)."""

    def __init__(self, block_size: int = 4) -> None:
        self.block_size = block_size
        self.blocks: Dict[str, Tuple[torch.Tensor, torch.Tensor]] = {}
        self.hits = 0
        self.misses = 0

    def _hash_prefix(self, tokens: List[int]) -> str:
        return hashlib.sha256(",".join(map(str, tokens)).encode("utf-8")).hexdigest()[:16]

    def get_or_compute(
        self,
        tokens: List[int],
        proj_k: torch.Tensor,
        proj_v: torch.Tensor,
        emb: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        n_blocks = len(tokens) // self.block_size
        k_parts, v_parts = [], []
        for b in range(n_blocks):
            end = (b + 1) * self.block_size
            key = self._hash_prefix(tokens[:end])
            if key in self.blocks:
                self.hits += 1
                kb, vb = self.blocks[key]
            else:
                self.misses += 1
                x = emb[tokens[b * self.block_size : end]]
                kb = torch.matmul(x, proj_k.t())
                vb = torch.matmul(x, proj_v.t())
                self.blocks[key] = (kb, vb)
            k_parts.append(kb)
            v_parts.append(vb)
        return torch.cat(k_parts, dim=0), torch.cat(v_parts, dim=0)


def main() -> int:
    torch.manual_seed(99)
    vocab, hidden = 64, 16
    emb = torch.randn(vocab, hidden)
    proj_k = torch.randn(hidden, hidden) * 0.2
    proj_v = torch.randn(hidden, hidden) * 0.2

    cache = PrefixKvCache(block_size=4)
    turns = [
        list(range(1, 9)),    # 8 tokens (2 blocks)
        list(range(1, 13)),   # 12 tokens (3 blocks, 2 cached)
        list(range(1, 17)),   # 16 tokens (4 blocks, 3 cached)
    ]

    for toks in turns:
        k_cached, v_cached = cache.get_or_compute(toks, proj_k, proj_v, emb)
        # Uncached reference
        x_full = emb[toks]
        k_ref = torch.matmul(x_full, proj_k.t())
        v_ref = torch.matmul(x_full, proj_v.t())
        assert torch.allclose(k_cached, k_ref, atol=1e-6)
        assert torch.allclose(v_cached, v_ref, atol=1e-6)

    total = cache.hits + cache.misses
    hit_rate = cache.hits / total
    assert hit_rate > 0.50, f"Expected >50% hit rate, got {hit_rate:.2%}"

    print(f"ATLAS-417 PASS: 3-turn prefix-cached streaming hit_rate={hit_rate:.1%} (>50%) with exact uncached parity.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
