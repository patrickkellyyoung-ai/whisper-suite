"""Deterministic greedy (argmax) token sampler for Whisper ATLAS.

``GreedySampler`` selects the single highest-probability token from a logits
vector at each step. It is fully deterministic: identical logits always yield
identical token IDs, which makes it the reference sampler for golden-model
tests and for verifying that a backend's forward pass is reproducible.

The sampler accepts logits in either of two common shapes:

- a flat 1-D sequence ``[vocab_size]`` (single step), or
- a 2-D batch ``[batch, vocab_size]`` (returns one argmax per row).

It never mutates the caller's logits and never applies temperature, top-k,
top-p, or penalties -- those are the job of other samplers in this package.
"""

from __future__ import annotations

from typing import List, Sequence, Union

LogitsLike = Union[Sequence[float], Sequence[Sequence[float]]]


class GreedySampler:
    """Deterministic argmax token selector.

    Parameters
    ----------
    ignore_index : int | None
        If set, this token ID is never selected (used to mask padding or a
        forbidden token). When the argmax falls on ``ignore_index`` the sampler
        falls back to the next-highest non-ignored token. Defaults to None.
    """

    def __init__(self, ignore_index: int | None = None) -> None:
        self.ignore_index = ignore_index

    def sample(self, logits: Sequence[float]) -> int:
        """Return the argmax token ID for a single step's logits.

        Parameters
        ----------
        logits : sequence of float
            A 1-D vector of raw (pre-softmax) logits of length ``vocab_size``.

        Returns
        -------
        int
            The token ID with the highest logit. Ties are broken toward the
            lowest index for full determinism.

        Raises
        ------
        ValueError
            If ``logits`` is empty or ``ignore_index`` is out of range.
        """
        if len(logits) == 0:
            raise ValueError("cannot sample from empty logits")
        first = logits[0]
        if isinstance(first, (list, tuple)):
            raise ValueError(
                f"GreedySampler.sample expects 1-D logits, got 2-D (use sample_batch)"
            )
        return self._argmax(list(logits))

    def sample_batch(self, logits: Sequence[Sequence[float]]) -> List[int]:
        """Return the argmax token ID for each row of a 2-D logits batch.

        Parameters
        ----------
        logits : sequence of sequence of float
            A 2-D array of shape ``[batch, vocab_size]``.

        Returns
        -------
        list of int
            One argmax token ID per row, in batch order.
        """
        rows = [list(row) for row in logits]
        if any(len(row) == 0 for row in rows):
            raise ValueError("cannot sample from empty vocabulary")
        return [self._argmax(row) for row in rows]

    def _argmax(self, values: List[float]) -> int:
        if self.ignore_index is None:
            return _argmax_index(values)
        if not (0 <= self.ignore_index < len(values)):
            raise ValueError(
                f"ignore_index {self.ignore_index} out of range for vocab size {len(values)}"
            )
        # Mask the ignored index to -inf, then argmax. If every token were
        # ignored (degenerate), fall back to the ignored index itself.
        masked = list(values)
        masked[self.ignore_index] = float("-inf")
        if all(v == float("-inf") for v in masked):
            return self.ignore_index
        return _argmax_index(masked)

    def __call__(self, logits: Sequence[float]) -> int:
        """Convenience alias for :meth:`sample`."""
        return self.sample(logits)


def _argmax_index(values: List[float]) -> int:
    """Return the index of the maximum value, ties toward the lowest index."""
    best_idx = 0
    best_val = values[0]
    for i in range(1, len(values)):
        if values[i] > best_val:
            best_val = values[i]
            best_idx = i
    return best_idx


def greedy_argmax(logits: Sequence[float]) -> int:
    """Module-level convenience: return the argmax token ID for ``logits``.

    Equivalent to ``GreedySampler().sample(logits)``.
    """
    return GreedySampler().sample(logits)


def main() -> int:
    """Run a quick self-check and print a pass token.

    Returns 0 on success, 1 on any failure.
    """
    sampler = GreedySampler()
    checks = [
        (sampler.sample([0.1, 0.9, 0.3, 0.5]), 1),
        (sampler.sample([-2.0, -1.0, 0.0, 1.0, 3.0, 2.0]), 4),
        (sampler.sample([0.5, 0.5, 0.5]), 0),
        (sampler.sample_batch([[0.1, 0.9], [0.8, 0.2], [0.5, 0.5]]), [1, 0, 0]),
        (GreedySampler(ignore_index=1).sample([0.1, 0.9, 0.8, 0.2]), 2),
    ]
    for got, expected in checks:
        if got != expected:
            print(f"FAIL: expected {expected}, got {got}")
            return 1
    print("ATLAS-147 GREEDY SAMPLER PASS: 5/5 checks ok")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
