"""Repetition, frequency, and presence penalties (ATLAS-150).

``apply_penalties`` always returns a new logit sequence. The caller's list
is left unchanged.
"""
from __future__ import annotations

import math
import sys
from typing import Optional, Sequence


class PenaltyError(ValueError):
    pass


def _counts(generated: Sequence[int]) -> dict[int, int]:
    counts: dict[int, int] = {}
    for token in generated:
        token_id = int(token)
        if token_id < 0:
            raise PenaltyError(f"token id must be >= 0, got {token_id}")
        counts[token_id] = counts.get(token_id, 0) + 1
    return counts


def apply_penalties(
    logits: Sequence[float],
    generated: Sequence[int],
    *,
    repetition_penalty: float = 1.0,
    frequency_penalty: float = 0.0,
    presence_penalty: float = 0.0,
) -> list[float]:
    """Return penalized logits. ``logits`` is never written."""
    if repetition_penalty <= 0:
        raise PenaltyError("repetition_penalty must be > 0")
    if not logits:
        raise PenaltyError("logits must be non-empty")
    original = [float(x) for x in logits]
    counts = _counts(generated)
    out = list(original)
    for token_id, count in counts.items():
        if token_id >= len(out):
            raise PenaltyError(f"token {token_id} is outside logit length {len(out)}")
        value = out[token_id]
        if repetition_penalty != 1.0:
            value = value / repetition_penalty if value > 0 else value * repetition_penalty
        value -= count * frequency_penalty
        if presence_penalty:
            value -= presence_penalty
        out[token_id] = value
    # Identity of the caller's buffer must survive even if they passed a list.
    if isinstance(logits, list):
        for i, value in enumerate(original):
            if logits[i] != value:
                raise PenaltyError("caller logits were mutated")
    return out


def softmax(logits: Sequence[float]) -> list[float]:
    if not logits:
        raise PenaltyError("logits must be non-empty")
    peak = max(logits)
    weights = [math.exp(x - peak) for x in logits]
    total = sum(weights)
    return [w / total for w in weights]


def _self_test() -> None:
    logits = [2.0, 1.5, 0.2, -0.4]
    caller = list(logits)
    penalized = apply_penalties(
        caller,
        generated=[1, 1, 3],
        repetition_penalty=1.2,
        frequency_penalty=0.3,
        presence_penalty=0.5,
    )
    assert caller == logits, "caller logits must stay intact"
    assert penalized is not caller
    before = softmax(logits)
    after = softmax(penalized)
    assert after[1] < before[1], "repeated token 1 must lose probability"
    assert after[3] < before[3], "repeated token 3 must lose probability"
    assert abs(sum(after) - 1.0) < 1e-9
    # Untouched token 0 keeps its logit; token 2 was never generated.
    assert penalized[2] == logits[2]
    assert penalized[0] == logits[0]
    # Positive logit is divided; negative logit is multiplied.
    only_rep = apply_penalties([1.2, -0.5], [0, 1], repetition_penalty=2.0)
    assert abs(only_rep[0] - 0.6) < 1e-9
    assert abs(only_rep[1] - (-1.0)) < 1e-9
    try:
        apply_penalties([0.0], [], repetition_penalty=0)
        raise AssertionError("zero penalty must fail")
    except PenaltyError:
        pass
    try:
        apply_penalties([0.1], [4])
        raise AssertionError("out of range token must fail")
    except PenaltyError:
        pass
    print("ATLAS_150_OK")


def main(argv: Optional[Sequence[str]] = None) -> int:
    if argv is None and len(sys.argv) == 1:
        _self_test()
        return 0
    raise SystemExit("penalties.py runs its self-test with no arguments")


if __name__ == "__main__":
    raise SystemExit(main())
