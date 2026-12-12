"""Context-length guard & truncation policy (ATLAS-153).

Enforces a model's ``context_length`` on a prompt token sequence with a
configurable policy:

* ``error``            -- raise :class:`ContextOverflowError` when the prompt
                          exceeds ``context_length``.
* ``sliding_truncate`` -- keep the *most recent* ``context_length`` tokens
                          (a sliding window) and report how many were dropped.

The guard never mutates the caller's list; it returns a new list. All logic is
pure Python with no numpy/torch dependency.
"""
from __future__ import annotations

import sys
from enum import Enum
from typing import Optional, Sequence


class ContextPolicy(str, Enum):
    ERROR = "error"
    SLIDING_TRUNCATE = "sliding_truncate"


class ContextOverflowError(ValueError):
    """Raised when a prompt exceeds ``context_length`` under the error policy."""

    def __init__(self, prompt_len: int, context_length: int) -> None:
        self.prompt_len = prompt_len
        self.context_length = context_length
        super().__init__(
            f"prompt of {prompt_len} tokens exceeds context_length {context_length}"
        )


class ContextGuard:
    """Enforce ``context_length`` on prompt token sequences.

    Parameters
    ----------
    context_length:
        Maximum number of tokens the model can attend to. Must be >= 1.
    policy:
        ``ContextPolicy.ERROR`` (raise on overflow) or
        ``ContextPolicy.SLIDING_TRUNCATE`` (keep the tail window).
    """

    def __init__(self, context_length: int, policy: ContextPolicy | str = ContextPolicy.ERROR) -> None:
        if not isinstance(context_length, int) or context_length < 1:
            raise ValueError("context_length must be an int >= 1")
        self.context_length = context_length
        self.policy = ContextPolicy(policy)

    def prepare(self, prompt_tokens: Sequence[int]) -> list[int]:
        """Return a token list that fits within ``context_length``.

        Under ``error`` an over-limit prompt raises :class:`ContextOverflowError`.
        Under ``sliding_truncate`` the trailing ``context_length`` tokens are kept
        and the leading overflow is dropped.
        """
        prompt_len = len(prompt_tokens)
        if prompt_len <= self.context_length:
            return list(prompt_tokens)
        if self.policy is ContextPolicy.ERROR:
            raise ContextOverflowError(prompt_len, self.context_length)
        # sliding window: keep the most recent context_length tokens
        return list(prompt_tokens[prompt_len - self.context_length:])

    def truncate(self, prompt_tokens: Sequence[int]) -> tuple[list[int], int]:
        """Sliding-window truncation returning ``(kept_tokens, dropped_count)``.

        Never raises; an in-limit prompt drops zero tokens.
        """
        prompt_len = len(prompt_tokens)
        if prompt_len <= self.context_length:
            return list(prompt_tokens), 0
        return list(prompt_tokens[prompt_len - self.context_length:]), prompt_len - self.context_length

    def __call__(self, prompt_tokens: Sequence[int]) -> list[int]:
        return self.prepare(prompt_tokens)


def _self_test() -> None:
    # in-limit prompt is a no-op under both policies
    g = ContextGuard(4, ContextPolicy.ERROR)
    assert g.prepare([1, 2, 3]) == [1, 2, 3]
    assert g.truncate([1, 2, 3]) == ([1, 2, 3], 0)

    # error policy raises on overflow with exact lengths
    try:
        g.prepare([1, 2, 3, 4, 5])
        raise AssertionError("error policy must raise on overflow")
    except ContextOverflowError as exc:
        assert exc.prompt_len == 5 and exc.context_length == 4

    # sliding policy keeps the tail window and reports the drop count
    g2 = ContextGuard(4, ContextPolicy.SLIDING_TRUNCATE)
    kept, dropped = g2.truncate([1, 2, 3, 4, 5, 6, 7])
    assert kept == [4, 5, 6, 7] and dropped == 3
    assert g2.prepare([1, 2, 3, 4, 5, 6, 7]) == [4, 5, 6, 7]

    # boundary: exactly context_length is allowed under both policies
    assert g.prepare([1, 2, 3, 4]) == [1, 2, 3, 4]
    assert g2.prepare([1, 2, 3, 4]) == [1, 2, 3, 4]

    # caller's list is never mutated
    src = [1, 2, 3, 4, 5, 6]
    g2.prepare(src)
    assert src == [1, 2, 3, 4, 5, 6]

    # policy accepts the string form and rejects bad values
    assert ContextGuard(4, "sliding_truncate").policy is ContextPolicy.SLIDING_TRUNCATE
    try:
        ContextGuard(0)
        raise AssertionError("context_length 0 must fail")
    except ValueError:
        pass
    try:
        ContextGuard(4, "bogus")
        raise AssertionError("bogus policy must fail")
    except ValueError:
        pass

    print("ATLAS-153 CONTEXT GUARD OK")


def main(argv: Optional[Sequence[str]] = None) -> int:
    if argv is None and len(sys.argv) == 1:
        _self_test()
        return 0
    raise SystemExit("context.py runs its self-test with no arguments")


if __name__ == "__main__":
    raise SystemExit(main())
