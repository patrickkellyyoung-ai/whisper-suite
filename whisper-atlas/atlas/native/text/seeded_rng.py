"""Request-local categorical sampling for reproducible native benchmarks."""
from __future__ import annotations

import math
import random
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Protocol


class RandomSource(Protocol):
    def random(self) -> float: ...


def categorical_sample(logits: Sequence[float], temperature: float, rng: RandomSource) -> int:
    """Sample finite logits in index order; negative infinity masks a token."""
    if not math.isfinite(temperature) or temperature <= 0.0:
        raise ValueError("sampling temperature must be finite and positive")
    if len(logits) == 0:
        raise ValueError("cannot sample empty logits")
    if any(math.isnan(logit) or logit == math.inf for logit in logits):
        raise ValueError("logits must be finite or negative infinity")
    max_logit = max(logits)
    if max_logit == -math.inf:
        raise ValueError("every token is masked")
    scaled = [math.exp((value - max_logit) / temperature) for value in logits]
    draw = rng.random()
    if not 0 <= draw < 1:
        raise ValueError("random source did not return a value in [0, 1)")
    threshold = draw * sum(scaled)
    cumulative = 0.0
    last = -1
    for token, weight in enumerate(scaled):
        if weight == 0:
            continue
        last = token
        cumulative += weight
        if threshold < cumulative:
            return token
    return last  # multiplication can round the threshold up to the exact sum


class SeededSampler:
    """Replay or fork a stream without mutating Python's global random state."""

    def __init__(self, seed: int | None):
        if seed is not None and type(seed) is not int:
            raise TypeError("seed must be an integer or None")
        self._random = random.Random(seed)

    def random(self) -> float:
        return self._random.random()

    def sample(self, logits: Sequence[float], temperature: float) -> int:
        return categorical_sample(logits, temperature, self)

    def fork(self) -> SeededSampler:
        copy = SeededSampler(0)
        copy._random.setstate(self._random.getstate())
        return copy


def main() -> int:
    import unittest

    tests = Path(__file__).resolve().parents[3] / "tests"
    suite = unittest.defaultTestLoader.discover(str(tests), pattern="test_native_seeded_rng.py")
    if suite.countTestCases() == 0 or not unittest.TextTestRunner(verbosity=2).run(suite).wasSuccessful():
        return 1
    print("ATLAS3_100_OK: seed replay, masked logits, and native generation verified")
    return 0


if __name__ == "__main__":
    sys.exit(main())
