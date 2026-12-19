"""Mirostat v2 feedback sampling for native autoregressive generation."""
from __future__ import annotations

import math
import sys
from collections.abc import Sequence
from pathlib import Path

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from atlas.native.text.seeded_rng import RandomSource, categorical_sample

_LOG2 = math.log(2.0)


class MirostatV2:
    """Keep the per-generation surprise threshold in bits.

    Candidate inclusion uses the full distribution. Feedback uses the
    renormalized distribution from which the token was actually drawn.
    """

    def __init__(self, *, tau: float = 5.0, eta: float = 0.1):
        if not math.isfinite(2 * tau) or tau <= 0:
            raise ValueError("tau must be finite and positive")
        if not math.isfinite(eta) or not 0 < eta <= 1:
            raise ValueError("eta must be in (0, 1]")
        self.tau = tau
        self.eta = eta
        self.mu = 2 * tau
        self.last_surprise: float | None = None

    def sample(self, logits: Sequence[float], *, temperature: float, rng: RandomSource) -> int:
        if not math.isfinite(temperature) or temperature <= 0:
            raise ValueError("Mirostat requires a finite positive temperature")
        if len(logits) == 0:
            raise ValueError("cannot sample empty logits")
        if any(math.isnan(value) or value == math.inf for value in logits):
            raise ValueError("logits must be finite or negative infinity")
        maximum = max(logits)
        if maximum == -math.inf:
            raise ValueError("every token is masked")

        ranked = sorted(range(len(logits)), key=lambda index: (-logits[index], index))
        log_weights = [(logits[index] - maximum) / temperature for index in ranked]
        log_total = math.log(math.fsum(math.exp(value) for value in log_weights))
        kept = 1  # Retain the most likely token even if it exceeds the threshold.
        for value in log_weights[1:]:
            if (log_total - value) / _LOG2 > self.mu:
                break
            kept += 1

        pool = log_weights[:kept]
        selected = categorical_sample(pool, 1.0, rng)
        log_kept_total = math.log(math.fsum(math.exp(value) for value in pool))
        surprise = (log_kept_total - pool[selected]) / _LOG2
        updated = self.mu - self.eta * (surprise - self.tau)
        if not math.isfinite(updated):
            raise ValueError("Mirostat surprise threshold exceeded the finite range")
        self.mu = updated
        self.last_surprise = surprise
        return ranked[selected]


def main() -> int:
    import unittest

    tests = Path(__file__).resolve().parents[3] / "tests"
    suite = unittest.defaultTestLoader.discover(str(tests), pattern="test_native_mirostat.py")
    if suite.countTestCases() == 0 or not unittest.TextTestRunner(verbosity=2).run(suite).wasSuccessful():
        return 1
    print("ATLAS3_098_OK: Mirostat v2 surprise feedback and native seeded generation verified")
    return 0


if __name__ == "__main__":
    sys.exit(main())
