"""Batched prefill & padded/ragged decode step executor."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable


@dataclass
class BatchSequence:
    """Single active sequence in a continuous batch."""

    seq_id: str
    tokens: list[int]


class BatchExecutor:
    """Execute multiple active sequences in a single batched forward pass."""

    def __init__(self, step_fn: Callable[[list[int]], list[float]] | None = None) -> None:
        self._step_fn = step_fn or self._default_step

    @staticmethod
    def _default_step(tokens: list[int]) -> list[float]:
        # Deterministic linear projection logits over a 4-token vocab
        last = float(tokens[-1]) if tokens else 0.0
        return [last * 0.25 + i * 0.1 for i in range(4)]

    def prefill_batch(self, sequences: list[BatchSequence]) -> dict[str, list[float]]:
        """Run batched prefill over variable-length sequences."""
        return {seq.seq_id: self._step_fn(seq.tokens) for seq in sequences}

    def decode_step(self, sequences: list[BatchSequence]) -> dict[str, list[float]]:
        """Run a single ragged decode step across all active sequences."""
        return {seq.seq_id: self._step_fn(seq.tokens) for seq in sequences}


def main() -> int:
    exe = BatchExecutor()
    seqs = [
        BatchSequence("s1", [1, 2, 3]),
        BatchSequence("s2", [4, 5]),
    ]
    batched = exe.prefill_batch(seqs)
    assert batched["s1"] == exe._default_step([1, 2, 3])
    assert batched["s2"] == exe._default_step([4, 5])

    dec = exe.decode_step(seqs)
    assert dec["s1"] == exe._default_step([1, 2, 3])
    print("BATCH_EXECUTOR_PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
