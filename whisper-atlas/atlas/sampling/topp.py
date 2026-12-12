"""Top-P (nucleus) & Min-P sampling for Whisper ATLAS.

After temperature scaling and softmax, Top-P (nucleus) sampling keeps the
smallest set of highest-probability tokens whose cumulative probability
reaches ``p``, then renormalizes and samples from that set. Min-P keeps every
token whose probability is at least ``min_p * max_prob`` (a relative floor),
which adapts the cutoff to the sharpness of the distribution.

This module implements both, with the same determinism rules the rest of the
sampling package uses:

  * Ties break to the lowest index, always. Ranking is decided by
    ``(-logit, index)`` so equal logits resolve identically everywhere.
  * ``temperature=0`` is greedy argmax sampling, not a division by zero.
  * Randomness is injected (a ``random.Random``), never global, so callers
    own their seeds and tests are reproducible.
  * Non-finite logits, non-positive temperatures, and out-of-range ``p``
    values are rejected loudly.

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


def _validate_p(p: float, name: str) -> float:
    value = float(p)
    if not math.isfinite(value) or not (0.0 < value <= 1.0):
        raise ValueError(f"{name} must be in (0, 1], got {p!r}")
    return value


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
    :func:`sample_top_p`); use :func:`top_p_probabilities` for the filtered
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


def top_p_probabilities(
    logits: Sequence[float],
    p: float = 1.0,
    temperature: float = 1.0,
    min_p: Optional[float] = None,
) -> List[float]:
    """Full-length probability list after temperature + Top-P (+ Min-P) filtering.

    Tokens outside the nucleus get exactly 0.0; the kept mass is renormalized
    to sum to 1. ``p=1.0`` disables Top-P filtering. When ``min_p`` is given,
    a token is additionally kept only if its probability is at least
    ``min_p * max_prob`` (relative floor). ``temperature=0`` puts all mass on
    the argmax (ties: lowest index).
    """
    values = _validate_logits(logits)
    temp = _validate_temperature(temperature)
    p_val = _validate_p(p, "p")
    if min_p is not None:
        min_p = _validate_p(min_p, "min_p")
    if temp == 0:
        probs = [0.0] * len(values)
        probs[greedy_index(values)] = 1.0
        return probs
    probs = softmax(values, temp)
    if p_val >= 1.0 and min_p is None:
        return probs
    order = ranked_indices(values)
    keep = set()
    cumulative = 0.0
    for index in order:
        keep.add(index)
        cumulative += probs[index]
        if cumulative >= p_val:
            break
    if min_p is not None:
        max_prob = max(probs)
        floor = min_p * max_prob
        keep = {i for i in keep if probs[i] >= floor}
    if not keep:
        # Degenerate: the floor removed everything; fall back to the argmax.
        keep = {order[0]}
    filtered = [probs[i] if i in keep else 0.0 for i in range(len(probs))]
    total = math.fsum(filtered)
    if total <= 0:  # pragma: no cover - softmax mass is always positive
        raise ArithmeticError("top-p filtering removed all probability mass")
    return [prob / total for prob in filtered]


def sample_top_p(
    logits: Sequence[float],
    p: float = 1.0,
    temperature: float = 1.0,
    min_p: Optional[float] = None,
    rng: Optional[random.Random] = None,
) -> int:
    """Sample one index from the temperature/Top-P/Min-P distribution.

    ``temperature=0`` returns the greedy argmax without touching the RNG.
    Otherwise one ``rng.random()`` draw walks the cumulative distribution in
    index order; pass a seeded ``random.Random`` for reproducible draws.
    """
    values = _validate_logits(logits)
    temp = _validate_temperature(temperature)
    if temp == 0:
        return greedy_index(values)
    probs = top_p_probabilities(values, p=p, temperature=temp, min_p=min_p)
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

    ``python atlas/sampling/topp.py`` runs the checks and prints the token.
    ``python atlas/sampling/topp.py 1.0,2.0,3.0 --p 0.9 --temperature 0.7 --seed 42``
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

    # Boundary: p=1.0 keeps everything (no filtering).
    all_kept = top_p_probabilities(logits, p=1.0)
    check("p=1.0 keeps all mass", abs(math.fsum(all_kept) - 1.0) < 1e-12 and all_kept == probs)

    # Boundary: p=0.01 keeps only the argmax (nucleus collapses to one token).
    tiny = top_p_probabilities(logits, p=0.01)
    check("p=0.01 collapses to argmax", tiny == [0.0, 0.0, 0.0, 1.0])

    # p=0.5 keeps the top two tokens and renormalizes.
    half = top_p_probabilities(logits, p=0.5)
    check("p=0.5 keeps top two and renormalizes",
          half[0] == 0.0 and half[1] == 0.0 and abs(math.fsum(half) - 1.0) < 1e-12)

    # Min-P: a relative floor that drops the tail.
    minp = top_p_probabilities(logits, p=1.0, min_p=0.5)
    check("min_p=0.5 drops the tail", minp[0] == 0.0 and abs(math.fsum(minp) - 1.0) < 1e-12)

    check("temperature=0 samples greedy without RNG", sample_top_p(logits, temperature=0.0) == 3)
    rng_a, rng_b = random.Random(42), random.Random(42)
    seq_a = [sample_top_p(logits, p=0.9, rng=rng_a) for _ in range(20)]
    seq_b = [sample_top_p(logits, p=0.9, rng=rng_b) for _ in range(20)]
    check("seeded RNG reproduces the same sequence", seq_a == seq_b)
    check("top-p samples never leave the nucleus", set(seq_a) <= {1, 2, 3} and 0 not in seq_a)

    failed = 0
    for name, ok in checks:
        print(f"  [{'PASS' if ok else 'FAIL'}] {name}")
        if not ok:
            failed += 1
    if failed:
        print(f"ATLAS-149 TOPP FAIL {failed}/{len(checks)}")
        return 1
    print(f"ATLAS-149 TOPP OK {len(checks)}/{len(checks)}")
    return 0


def _cli(args: Sequence[str]) -> int:
    logits = None
    p = 1.0
    min_p: Optional[float] = None
    temperature = 1.0
    seed: Optional[int] = None
    i = 0
    while i < len(args):
        arg = args[i]
        if arg == "--p" and i + 1 < len(args):
            p = float(args[i + 1]); i += 2
        elif arg == "--min-p" and i + 1 < len(args):
            min_p = float(args[i + 1]); i += 2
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
        print("usage: topp.py <logit,logit,...> [--p P] [--min-p MP] [--temperature T] [--seed S]",
              file=sys.stderr)
        return 2
    rng = random.Random(seed) if seed is not None else None
    index = sample_top_p(logits, p=p, min_p=min_p, temperature=temperature, rng=rng)
    probs = top_p_probabilities(logits, p=p, min_p=min_p, temperature=temperature)
    print(f"sampled_index={index}")
    print("probabilities=" + ",".join(f"{prob:.6f}" for prob in probs))
    print("ATLAS-149 TOPP OK", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
