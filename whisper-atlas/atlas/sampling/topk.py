"""Temperature & Top-K sampling for Whisper ATLAS.

Generation samples the next token from model logits in two steps: temperature
scaling (divide by T, then softmax - T<1 sharpens, T>1 flattens) and Top-K
filtering (keep only the k highest-probability tokens, renormalize). This
module implements exactly that, with the determinism rules a testable sampler
needs:

  * Ties break to the lowest index, always. Argmax and Top-K membership are
    both decided by (-logit, index), so equal logits resolve the same way
    everywhere and a seeded run reproduces exactly.
  * ``temperature=0`` is greedy argmax sampling, not a division by zero.
  * Randomness is injected (a ``random.Random``), never global, so callers
    own their seeds and tests are reproducible.
  * Non-finite logits and non-positive temperatures are rejected loudly:
    a NaN logit quietly poisoning a distribution is worse than an error.

Pure standard library. No numpy, no torch - logits in, index out.
"""

from __future__ import annotations

import math
import random
import sys
from typing import List, Optional, Sequence

sys.stdout.reconfigure(encoding="utf-8", errors="replace")


def _validate_logits(logits: Sequence[float]) -> List[float]:
    values = [float(v) for v in logits]
    if not values:
        raise ValueError("logits must be non-empty")
    for v in values:
        if not math.isfinite(v):
            raise ValueError(f"logit must be finite, got {v!r}")
    return values


def _validate_temperature(temperature: float) -> float:
    temp = float(temperature)
    if not math.isfinite(temp) or temp < 0:
        raise ValueError(f"temperature must be finite and >= 0, got {temperature!r}")
    return temp


def _validate_k(k: Optional[int], size: int) -> Optional[int]:
    if k is None:
        return None
    if isinstance(k, bool) or not isinstance(k, int):
        raise TypeError(f"k must be an int or None, got {type(k).__name__}")
    if k <= 0:
        raise ValueError(f"k must be positive (or None to disable), got {k}")
    return min(k, size)


def ranked_indices(logits: Sequence[float]) -> List[int]:
    """Indices sorted best-first by (-logit, index): ties go to the lowest index."""
    values = _validate_logits(logits)
    return sorted(range(len(values)), key=lambda i: (-values[i], i))


def greedy_index(logits: Sequence[float]) -> int:
    """Argmax of the logits; ties resolve to the lowest index."""
    return ranked_indices(logits)[0]


def softmax(logits: Sequence[float], temperature: float = 1.0) -> List[float]:
    """Numerically stable softmax of logits / temperature.

    ``temperature`` must be > 0 here (temperature=0 is greedy sampling, see
    :func:`sample_top_k`); use :func:`top_k_probabilities` for the filtered
    distribution generation actually samples from.
    """
    values = _validate_logits(logits)
    temp = _validate_temperature(temperature)
    if temp == 0:
        raise ValueError("temperature=0 is greedy argmax; softmax needs temperature > 0")
    scaled = [v / temp for v in values]
    peak = max(scaled)
    exps = [math.exp(v - peak) for v in scaled]
    total = math.fsum(exps)
    return [e / total for e in exps]


def top_k_probabilities(
    logits: Sequence[float], k: Optional[int] = None, temperature: float = 1.0
) -> List[float]:
    """Full-length probability list after temperature + Top-K filtering.

    Tokens outside the top-k get exactly 0.0; the kept mass is renormalized
    to sum to 1. ``k=None`` disables filtering. With ``k=1`` all mass goes
    to the argmax (ties: lowest index).
    """
    values = _validate_logits(logits)
    temp = _validate_temperature(temperature)
    limit = _validate_k(k, len(values))
    if temp == 0:
        probs = [0.0] * len(values)
        probs[greedy_index(values)] = 1.0
        return probs
    probs = softmax(values, temp)
    if limit is None or limit >= len(values):
        return probs
    keep = set(ranked_indices(values)[:limit])
    filtered = [p if i in keep else 0.0 for i, p in enumerate(probs)]
    total = math.fsum(filtered)
    if total <= 0:  # pragma: no cover - softmax mass is always positive
        raise ArithmeticError("top-k filtering removed all probability mass")
    return [p / total for p in filtered]


def sample_top_k(
    logits: Sequence[float],
    k: Optional[int] = None,
    temperature: float = 1.0,
    rng: Optional[random.Random] = None,
) -> int:
    """Sample one index from the temperature/Top-K distribution.

    ``temperature=0`` returns the greedy argmax without touching the RNG.
    Otherwise one ``rng.random()`` draw walks the cumulative distribution in
    index order; pass a seeded ``random.Random`` for reproducible draws.
    """
    values = _validate_logits(logits)
    temp = _validate_temperature(temperature)
    if temp == 0:
        return greedy_index(values)
    probs = top_k_probabilities(values, k=k, temperature=temp)
    draw = (rng if rng is not None else random).random()
    cumulative = 0.0
    for index, prob in enumerate(probs):
        cumulative += prob
        if draw < cumulative:
            return index
    # Floating-point tail: the last kept token owns the remainder.
    for index in range(len(probs) - 1, -1, -1):
        if probs[index] > 0:
            return index
    raise AssertionError("unreachable: distribution had no positive mass")  # pragma: no cover


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Self-check entry point, or one-shot sample with CLI args.

    ``python atlas/sampling/topk.py`` runs the checks and prints the token.
    ``python atlas/sampling/topk.py 1.0,2.0,3.0 --k 2 --temperature 0.7 --seed 42``
    prints the sampled index (and the filtered distribution) for real logits.
    """
    args = list(sys.argv[1:] if argv is None else argv)
    if args:
        return _cli(args)

    checks = []

    def check(name: str, ok: bool) -> None:
        checks.append((name, bool(ok)))

    logits = [0.0, 1.0, 2.0, 3.0]
    probs = softmax(logits)
    check("softmax sums to 1", abs(math.fsum(probs) - 1.0) < 1e-12)
    check("softmax is order-preserving", probs == sorted(probs))
    check("greedy picks argmax, ties to lowest index", greedy_index([1.0, 3.0, 3.0, 0.0]) == 1)
    top1 = top_k_probabilities(logits, k=1)
    check("k=1 puts all mass on argmax", top1 == [0.0, 0.0, 0.0, 1.0])
    top2 = top_k_probabilities(logits, k=2)
    check("k=2 zeroes the rest and renormalizes",
          top2[0] == 0.0 and top2[1] == 0.0 and abs(math.fsum(top2) - 1.0) < 1e-12)
    sharp = top_k_probabilities(logits, temperature=0.1)
    flat = top_k_probabilities(logits, temperature=10.0)
    check("low temperature sharpens", max(sharp) > max(flat))
    check("temperature=0 samples greedy without RNG", sample_top_k(logits, temperature=0.0) == 3)
    rng_a, rng_b = random.Random(42), random.Random(42)
    seq_a = [sample_top_k(logits, k=3, rng=rng_a) for _ in range(20)]
    seq_b = [sample_top_k(logits, k=3, rng=rng_b) for _ in range(20)]
    check("seeded RNG reproduces the same sequence", seq_a == seq_b)
    check("top-k samples never leave the top-k set", set(seq_a) <= {1, 2, 3})

    failed = 0
    for name, ok in checks:
        print(f"  [{'PASS' if ok else 'FAIL'}] {name}")
        if not ok:
            failed += 1
    if failed:
        print(f"ATLAS148_TOPK_FAIL {failed}/{len(checks)}")
        return 1
    print(f"ATLAS148_TOPK_OK {len(checks)}/{len(checks)}")
    return 0


def _cli(args: Sequence[str]) -> int:
    logits = None
    k: Optional[int] = None
    temperature = 1.0
    seed: Optional[int] = None
    i = 0
    while i < len(args):
        arg = args[i]
        if arg == "--k" and i + 1 < len(args):
            k = int(args[i + 1]); i += 2
        elif arg == "--temperature" and i + 1 < len(args):
            temperature = float(args[i + 1]); i += 2
        elif arg == "--seed" and i + 1 < len(args):
            seed = int(args[i + 1]); i += 2
        elif logits is None and not arg.startswith("--"):
            logits = [float(part) for part in arg.split(",") if part.strip() != ""]; i += 1
        else:
            print(f"unrecognized argument: {arg}", file=sys.stderr)
            return 2
    if not logits:
        print("usage: topk.py <logit,logit,...> [--k N] [--temperature T] [--seed S]", file=sys.stderr)
        return 2
    rng = random.Random(seed) if seed is not None else None
    index = sample_top_k(logits, k=k, temperature=temperature, rng=rng)
    probs = top_k_probabilities(logits, k=k, temperature=temperature)
    print(f"sampled_index={index}")
    print("probabilities=" + ",".join(f"{p:.6f}" for p in probs))
    print("ATLAS148_TOPK_OK", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
