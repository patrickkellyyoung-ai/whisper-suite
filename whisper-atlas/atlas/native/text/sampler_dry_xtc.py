"""DRY phrase repetition penalties and probabilistic XTC head exclusion."""
from __future__ import annotations

import math
import sys
from collections.abc import Collection, Sequence
from pathlib import Path

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from atlas.native.text.seeded_rng import RandomSource


def _match_lengths(tokens: Sequence[int]) -> list[int]:
    """Z lengths: match each reversed history suffix against the recent prefix."""
    lengths = [0] * len(tokens)
    left = right = 0
    for index in range(1, len(tokens)):
        if index < right:
            lengths[index] = min(right - index, lengths[index - left])
        while index + lengths[index] < len(tokens) and tokens[lengths[index]] == tokens[index + lengths[index]]:
            lengths[index] += 1
        if index + lengths[index] > right:
            left, right = index, index + lengths[index]
    return lengths


def apply_dry(logits: Sequence[float], history: Sequence[int], *, multiplier: float,
              base: float = 1.75, allowed_length: int = 2, last_n: int = 128,
              breakers: Collection[int] = ()) -> list[float]:
    """Penalize a token that continues a repeated suffix within the recent window."""
    if not math.isfinite(multiplier) or multiplier < 0 or not math.isfinite(base) or base < 1:
        raise ValueError("DRY requires nonnegative multiplier and finite base >= 1")
    if type(allowed_length) is not int or allowed_length < 1 or type(last_n) is not int or last_n < 0:
        raise ValueError("DRY requires allowed_length >= 1 and last_n >= 0")
    scores = list(logits)
    if not multiplier or not last_n:
        return scores
    recent = []
    for token in reversed(history[-last_n:]):
        if type(token) is not int or not 0 <= token < len(scores):
            raise ValueError("DRY history token outside the vocabulary")
        if token in breakers:
            break
        recent.append(token)
    longest = {}
    lengths = _match_lengths(recent)
    for index in range(1, len(recent)):
        length = lengths[index]
        if length >= allowed_length:
            continuation = recent[index - 1]
            longest[continuation] = max(longest.get(continuation, 0), length)
    for token, length in longest.items():
        try:
            penalty = multiplier * base ** (length - allowed_length)
        except OverflowError as exc:
            raise ValueError("DRY penalty exceeded the finite range") from exc
        if not math.isfinite(penalty):
            raise ValueError("DRY penalty exceeded the finite range")
        scores[token] -= penalty
    return scores


def apply_xtc(logits: Sequence[float], *, probability: float, threshold: float,
              temperature: float, rng: RandomSource) -> list[float]:
    """Sometimes drop the most likely tokens, preserving the last above threshold."""
    if not 0 <= probability <= 1 or not 0 <= threshold <= 1:
        raise ValueError("XTC probability and threshold must be in [0, 1]")
    scores = list(logits)
    if not probability:
        return scores
    if not math.isfinite(temperature) or temperature <= 0:
        raise ValueError("XTC requires a finite positive temperature")
    if not scores or any(math.isnan(value) or value == math.inf for value in scores):
        raise ValueError("XTC requires finite or masked logits")
    peak = max(scores)
    if peak == -math.inf:
        raise ValueError("XTC cannot sample fully masked logits")
    weights = [math.exp((value - peak) / temperature) for value in scores]
    cutoff = math.fsum(weights) * threshold
    eligible = [token for token, weight in enumerate(weights) if weight > 0 and weight >= cutoff]
    if len(eligible) > 1 and (probability == 1 or rng.random() < probability):
        survivor = min(eligible, key=lambda token: (weights[token], token))
        for token in eligible:
            if token != survivor:
                scores[token] = -math.inf
    return scores


def main() -> int:
    import unittest

    tests = Path(__file__).resolve().parents[3] / "tests"
    suite = unittest.defaultTestLoader.discover(str(tests), pattern="test_native_dry_xtc.py")
    if suite.countTestCases() == 0 or not unittest.TextTestRunner(verbosity=2).run(suite).wasSuccessful():
        return 1
    print("ATLAS3_097_OK: DRY phrase penalties and seeded XTC masking verified")
    return 0


if __name__ == "__main__":
    sys.exit(main())
