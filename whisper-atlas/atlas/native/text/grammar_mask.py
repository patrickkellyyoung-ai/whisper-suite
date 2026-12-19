"""Bitmask logit filter for grammar-constrained decoding (ATLAS3-093).

At each step the grammar engine decides which vocabulary tokens may come next.
This module turns that decision into a packed bitmask and applies it to the
logits:

* ``pack_bits`` / ``unpack_bits``: a boolean allowed-set <-> uint8 bitmask,
  little-endian within each byte (bit i of token t is ``mask[t >> 3] >> (t & 7) & 1``).
* ``allowed_from_prefix``: build the allowed set from a prefix predicate. A
  token is allowed when ``accepts_prefix(current + token_text)`` is true.
* ``apply_mask``: sets disallowed logits to -inf, with NumPy or torch (CUDA).
* ``constrained_argmax``: greedy choice among the allowed tokens. It raises if
  nothing is allowed, so a dead grammar state is never silently sampled.
"""

from __future__ import annotations

from typing import Callable, Sequence

import numpy as np


class MaskError(ValueError):
    """Raised for a dead grammar state or malformed masks."""


def pack_bits(allowed: np.ndarray) -> np.ndarray:
    a = np.asarray(allowed, dtype=bool).reshape(-1)
    if a.size == 0:
        raise MaskError("empty vocabulary")
    return np.packbits(a, bitorder="little")


def unpack_bits(packed: np.ndarray, vocab_size: int) -> np.ndarray:
    p = np.asarray(packed, dtype=np.uint8).reshape(-1)
    if vocab_size <= 0:
        raise MaskError("vocab_size must be positive")
    if p.size * 8 < vocab_size:
        raise MaskError("mask is too short for the vocabulary")
    bits = np.unpackbits(p, bitorder="little")[:vocab_size]
    return bits.astype(bool)


def allowed_from_prefix(vocab_texts: Sequence[str], accepts_prefix: Callable[[str], bool],
                        current: str, require_any: bool = True) -> np.ndarray:
    """Allowed tokens: those whose text keeps ``current + text`` a valid prefix."""
    out = np.zeros(len(vocab_texts), dtype=bool)
    for t, text in enumerate(vocab_texts):
        if text == "":
            continue
        out[t] = bool(accepts_prefix(current + text))
    if require_any and not out.any():
        raise MaskError("grammar is in a dead state: no token is allowed")
    return out


def apply_mask(logits, allowed_bool):
    """Return logits with disallowed entries set to -inf. Works on NumPy and torch."""
    if isinstance(logits, np.ndarray):
        a = np.asarray(allowed_bool, dtype=bool)
        if a.shape != logits.shape[-1:]:
            raise MaskError("mask shape does not match the vocabulary dimension")
        out = logits.astype(np.float64, copy=True)
        out[..., ~a] = -np.inf
        return out
    import torch  # noqa: PLC0415

    a = allowed_bool if torch.is_tensor(allowed_bool) else torch.as_tensor(
        np.asarray(allowed_bool, dtype=bool), device=logits.device)
    if a.shape != logits.shape[-1:]:
        raise MaskError("mask shape does not match the vocabulary dimension")
    return logits.masked_fill(~a, float("-inf"))


def constrained_argmax(logits: np.ndarray, allowed_bool: np.ndarray) -> int:
    masked = apply_mask(np.asarray(logits, dtype=np.float64), allowed_bool)
    if not np.isfinite(masked).any():
        raise MaskError("no allowed token has a finite logit")
    return int(np.argmax(masked))


def constrained_greedy_decode(step_logits: Callable[[list[int]], np.ndarray],
                              vocab_texts: Sequence[str],
                              accepts_prefix: Callable[[str], bool],
                              is_complete: Callable[[str], bool],
                              eos_id: int, max_tokens: int) -> tuple[list[int], str]:
    """Greedy decode under a grammar. Stops at ``eos_id`` or ``max_tokens``.

    ``accepts_prefix`` says whether a text can still be extended into the
    language. ``is_complete`` says whether the text is a full sentence. EOS is
    allowed only when the text is complete, so the output is always a whole
    sentence of the grammar, or a valid prefix when the token budget runs out.
    """
    ids: list[int] = []
    text = ""
    for _ in range(max_tokens):
        logits = step_logits(ids)
        allowed = allowed_from_prefix(vocab_texts, accepts_prefix, text, require_any=False)
        allowed[eos_id] = bool(text != "" and is_complete(text))
        if not allowed.any():
            raise MaskError("dead end: nothing allowed and EOS not permitted")
        tok = constrained_argmax(logits, allowed)
        if tok == eos_id:
            return ids, text
        ids.append(tok)
        text += vocab_texts[tok]
    return ids, text
