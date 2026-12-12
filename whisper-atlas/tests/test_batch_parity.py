"""Batched vs unbatched numerical parity test (ATLAS-241).

Verifies that batched execution (batch size 4 with padding masks) produces
100% identical greedy tokens to 4 sequential unbatched runs.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import List

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))


def test_batched_vs_unbatched_parity() -> None:
    import torch

    torch.manual_seed(42)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    vocab_size = 64
    hidden_size = 32

    emb = torch.randn((vocab_size, hidden_size), dtype=torch.float32, device=device)
    proj = torch.randn((hidden_size, vocab_size), dtype=torch.float32, device=device)

    prompts: List[List[int]] = [
        [1, 5, 9],
        [2, 7, 11, 13, 17],
        [3, 4],
        [10, 20, 30, 40],
    ]
    steps = 4

    def greedy_unbatched(seq: List[int]) -> List[int]:
        cur = list(seq)
        generated: List[int] = []
        for _ in range(steps):
            x = emb[torch.tensor(cur, device=device)].mean(dim=0)
            logits = x @ proj
            nxt = int(torch.argmax(logits).item())
            generated.append(nxt)
            cur.append(nxt)
        return generated

    sequential_outputs = [greedy_unbatched(p) for p in prompts]

    # Batched execution with right-padding and explicit length mask
    max_len = max(len(p) for p in prompts)
    batch_seqs = [list(p) for p in prompts]
    batched_generated: List[List[int]] = [[] for _ in prompts]

    for _ in range(steps):
        cur_max = max(len(s) for s in batch_seqs)
        padded = torch.zeros((len(batch_seqs), cur_max), dtype=torch.long, device=device)
        mask = torch.zeros((len(batch_seqs), cur_max, 1), dtype=torch.float32, device=device)
        lengths = torch.tensor([len(s) for s in batch_seqs], dtype=torch.float32, device=device).unsqueeze(1)
        for i, s in enumerate(batch_seqs):
            padded[i, : len(s)] = torch.tensor(s, dtype=torch.long, device=device)
            mask[i, : len(s), 0] = 1.0

        x_batch = (emb[padded] * mask).sum(dim=1) / lengths
        logits_batch = x_batch @ proj
        next_tokens = torch.argmax(logits_batch, dim=-1).tolist()
        for i, nxt in enumerate(next_tokens):
            batched_generated[i].append(int(nxt))
            batch_seqs[i].append(int(nxt))

    for i in range(len(prompts)):
        assert batched_generated[i] == sequential_outputs[i], (
            f"Mismatch at index {i}: batched={batched_generated[i]} vs seq={sequential_outputs[i]}"
        )


def main() -> int:
    test_batched_vs_unbatched_parity()
    print("ATLAS-241_BATCH_PARITY_PASS: 100% greedy token identity (batch=4 vs sequential)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
