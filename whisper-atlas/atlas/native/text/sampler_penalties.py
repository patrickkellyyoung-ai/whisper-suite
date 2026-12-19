"""Repetition, frequency and presence penalty kernel (Whisper ATLAS v3 native sampler).

Semantics follow the standard llama.cpp sampler chain:
  repetition: for each distinct token seen in the last `last_n` tokens,
              logit > 0  -> logit / repeat_penalty
              logit <= 0 -> logit * repeat_penalty
  frequency:  logit -= count_in_window * frequency_penalty
  presence:   logit -= presence_penalty  if the token appears at least once in the window

A penalty of 1.0 (repeat), 0.0 (frequency/presence) is a no-op. `last_n` of 0 disables
the window; -1 means use the whole history.
"""

import math


class PenaltyError(ValueError):
    pass


def _validate(logits, repeat_penalty, frequency_penalty, presence_penalty, last_n):
    if not logits:
        raise PenaltyError("logits must be non-empty")
    for x in logits:
        if not math.isfinite(x):
            raise PenaltyError("logits must be finite")
    if repeat_penalty <= 0:
        raise PenaltyError("repeat_penalty must be > 0")
    if last_n < -1:
        raise PenaltyError("last_n must be >= -1")


def apply_penalties(
    logits,
    history,
    repeat_penalty=1.0,
    frequency_penalty=0.0,
    presence_penalty=0.0,
    last_n=64,
):
    """Return a new list of logits with penalties applied. Inputs are not mutated.

    logits:  sequence of floats, one per vocabulary id.
    history: sequence of token ids generated so far (oldest first).
    """
    _validate(logits, repeat_penalty, frequency_penalty, presence_penalty, last_n)
    vocab = len(logits)
    if last_n == 0 or not history:
        window = []
    elif last_n == -1 or last_n >= len(history):
        window = list(history)
    else:
        window = list(history[-last_n:])

    counts = {}
    for tok in window:
        if not 0 <= tok < vocab:
            raise PenaltyError(f"token id {tok} outside vocabulary of size {vocab}")
        counts[tok] = counts.get(tok, 0) + 1

    out = list(logits)
    for tok, n in counts.items():
        x = out[tok]
        if repeat_penalty != 1.0:
            x = x / repeat_penalty if x > 0 else x * repeat_penalty
        if frequency_penalty != 0.0:
            x -= n * frequency_penalty
        if presence_penalty != 0.0:
            x -= presence_penalty
        out[tok] = x
    return out


def main():
    logits = [2.0, -1.0, 0.5, 3.0]
    got = apply_penalties(logits, [3, 3, 1], repeat_penalty=2.0,
                          frequency_penalty=0.5, presence_penalty=0.25, last_n=-1)
    # token 3: 3.0/2=1.5, count 2 -> -1.0 -> 0.5, presence -> 0.25
    # token 1: -1.0*2=-2.0, count 1 -> -0.5 -> -2.5, presence -> -2.75
    assert abs(got[3] - 0.25) < 1e-9, got
    assert abs(got[1] - (-2.75)) < 1e-9, got
    assert got[0] == 2.0 and got[2] == 0.5, got
    print("SAMPLER_PENALTIES_OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
