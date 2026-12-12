"""Stop-condition engine for autoregressive generation (ATLAS-151).

Decides when a generation loop must halt and, crucially, stops *cleanly*:
a matched stop string is never leaked into the emitted output. Supports
EOS-token stops, a hard max-token budget, multi-token stop strings (a stop
string may be split across several generated tokens), and mid-stream
cancellation via a caller-supplied predicate.

The controller is fed one generated token at a time. Each ``step`` returns a
:class:`StopDecision` telling the loop whether to halt and what text (if any)
to emit for that token. The caller accumulates ``decision.emit``; the stop
string itself is truncated out before it is ever returned.
"""
from __future__ import annotations

import sys
from dataclasses import dataclass
from enum import Enum
from typing import Callable, Optional, Sequence


class StopReason(str, Enum):
    """Why generation stopped."""

    EOS = "eos"
    MAX_TOKENS = "max_tokens"
    STOP_STRING = "stop_string"
    CANCELLED = "cancelled"


class StopError(ValueError):
    """Raised when the controller is used incorrectly (e.g. stepped after stop)."""


@dataclass(frozen=True)
class StopDecision:
    """Outcome of feeding one token to the controller.

    ``should_stop`` is True when the loop must halt. ``emit`` is the text to
    append to the output for this step (empty when the token is consumed by a
    stop condition). ``reason`` and ``matched_stop`` describe the stop.
    """

    should_stop: bool
    reason: Optional[StopReason]
    emit: str
    matched_stop: Optional[str] = None


class StopController:
    """Tracks generated tokens and decides when generation must stop.

    Args:
        eos_token_id: If the generator emits this token id, stop (the EOS
            token is not emitted).
        max_tokens: Hard cap on the number of generated tokens. Reaching it
            stops the loop (the token that crosses the cap is not emitted).
        stop_strings: Sequence of strings that terminate generation. The
            first occurrence of any stop string in the accumulated output is
            truncated out of the emitted text.
        cancel: Optional zero-arg predicate. When it returns True the loop
            stops with ``CANCELLED``. A mutable flag object (e.g. a
            ``threading.Event``) can be passed via a lambda.
    """

    def __init__(
        self,
        *,
        eos_token_id: Optional[int] = None,
        max_tokens: Optional[int] = None,
        stop_strings: Sequence[str] = (),
        cancel: Optional[Callable[[], bool]] = None,
    ) -> None:
        if max_tokens is not None and max_tokens < 1:
            raise StopError("max_tokens must be >= 1")
        self.eos_token_id = eos_token_id
        self.max_tokens = max_tokens
        self.stop_strings = tuple(s for s in stop_strings if s)
        self._cancel = cancel
        self._tokens = 0
        self._text = ""  # raw accumulated text (may end with a stop string)
        self._clean = ""  # emitted text, stop string never included
        self._stopped = False
        self.reason: Optional[StopReason] = None
        self.matched_stop: Optional[str] = None

    @property
    def stopped(self) -> bool:
        return self._stopped

    @property
    def tokens_generated(self) -> int:
        return self._tokens

    @property
    def emitted_text(self) -> str:
        """Clean output so far; never contains a matched stop string."""
        return self._clean

    def step(self, token_id: int, token_text: str) -> StopDecision:
        """Feed one generated token and decide whether to stop.

        ``token_text`` is the decoded text of the token (may be empty for
        special tokens). Returns a :class:`StopDecision`; the caller should
        append ``decision.emit`` to its output and halt when
        ``decision.should_stop`` is True.
        """
        if self._stopped:
            raise StopError("controller already stopped; create a new one")
        self._tokens += 1

        # Mid-stream cancellation is checked before anything else so a cancel
        # request is honoured even on the very next token.
        if self._cancel is not None and self._cancel():
            self._finish(StopReason.CANCELLED)
            return StopDecision(True, StopReason.CANCELLED, "", None)

        if self.eos_token_id is not None and token_id == self.eos_token_id:
            self._finish(StopReason.EOS)
            return StopDecision(True, StopReason.EOS, "", None)

        if self.max_tokens is not None and self._tokens > self.max_tokens:
            self._finish(StopReason.MAX_TOKENS)
            return StopDecision(True, StopReason.MAX_TOKENS, "", None)

        prev_len = len(self._text)
        self._text += token_text

        # Stop-string detection: the first occurrence of any stop string in
        # the accumulated output halts generation and is truncated out. Using
        # find() (not just a suffix check) handles a stop string that appears
        # mid-token, and the prev_len delta handles a stop string that spans
        # several tokens.
        for s in self.stop_strings:
            idx = self._text.find(s)
            if idx != -1:
                emit = self._text[:idx][prev_len:]
                self._clean = self._clean + emit
                self._finish(StopReason.STOP_STRING, matched=s)
                return StopDecision(True, StopReason.STOP_STRING, emit, s)

        self._clean = self._text
        return StopDecision(False, None, token_text, None)

    def _finish(self, reason: StopReason, matched: Optional[str] = None) -> None:
        self._stopped = True
        self.reason = reason
        self.matched_stop = matched


def _self_test() -> None:
    # 1. Multi-token stop string "END" split across "E", "N", "D" must stop
    #    and must NOT leak "END" into the output.
    c = StopController(stop_strings=["END"])
    out = []
    for tok_id, tok_text in ((1, "E"), (2, "N"), (3, "D")):
        d = c.step(tok_id, tok_text)
        out.append(d.emit)
        if d.should_stop:
            break
    assert c.reason == StopReason.STOP_STRING
    assert c.matched_stop == "END"
    assert "".join(out) == "EN", f"stop string leaked: {''.join(out)!r}"
    assert c.emitted_text == "EN"

    # 2. Mid-stream cancellation stops on the next token.
    flag = {"cancelled": False}
    c = StopController(cancel=lambda: flag["cancelled"])
    d = c.step(1, "hello")
    assert not d.should_stop
    flag["cancelled"] = True
    d = c.step(2, " world")
    assert d.should_stop and d.reason == StopReason.CANCELLED
    assert d.emit == ""

    # 3. EOS token stops and is not emitted.
    c = StopController(eos_token_id=7)
    d = c.step(7, "<eos>")
    assert d.should_stop and d.reason == StopReason.EOS
    assert d.emit == ""

    # 4. max_tokens cap stops without emitting the crossing token.
    c = StopController(max_tokens=2)
    d1 = c.step(1, "a")
    d2 = c.step(2, "b")
    d3 = c.step(3, "c")
    assert not d1.should_stop and not d2.should_stop
    assert d3.should_stop and d3.reason == StopReason.MAX_TOKENS
    assert d3.emit == ""

    # 5. Stop string appearing mid-token is truncated at the stop string.
    c = StopController(stop_strings=["END"])
    d = c.step(1, "helloENDX")
    assert d.should_stop and d.reason == StopReason.STOP_STRING
    assert d.emit == "hello"

    # 6. Stepping a stopped controller is an error.
    c = StopController(stop_strings=["STOP"])
    c.step(1, "STOP")
    try:
        c.step(2, "x")
        raise AssertionError("stepping a stopped controller must fail")
    except StopError:
        pass

    print("ATLAS_151_OK")


def main(argv: Optional[Sequence[str]] = None) -> int:
    if argv is None and len(sys.argv) == 1:
        _self_test()
        return 0
    raise SystemExit("stop.py runs its self-test with no arguments")


if __name__ == "__main__":
    raise SystemExit(main())
