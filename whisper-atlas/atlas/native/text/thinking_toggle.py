"""Thinking / reasoning toggle (enable_thinking true/false) controller.

Pillar 3 of Whisper ATLAS v3.0 Zero-Wrapper: native chat templates, no llama.cpp.

Qwen3-style models reason inside <think>...</think>. enable_thinking=False is
implemented by appending an empty think block to the assistant generation prefix,
so the model skips reasoning and answers directly. This module:

  generation_prefix(enable_thinking)  the exact assistant prefix to append
  split_reasoning(text)               (reasoning, answer, complete) for a full response
  ThinkStreamSplitter                 incremental split for streamed chunks; tags may
                                      be split across chunk boundaries

If enable_thinking is False but the model still emits a <think> block, that block
is removed from the answer and reported as reasoning, so callers never show it.

Run directly for the self-test; a passing run prints THINKING_TOGGLE_PASS.
"""
from __future__ import annotations

import sys
from dataclasses import dataclass
from typing import List, Tuple

OPEN_TAG = "<think>"
CLOSE_TAG = "</think>"
ASSISTANT_START = "<|im_start|>assistant\n"
EMPTY_THINK = "<think>\n\n</think>\n\n"


def generation_prefix(enable_thinking: bool) -> str:
    """Assistant turn prefix. With thinking off, an empty think block is pre-filled."""
    return ASSISTANT_START + ("" if enable_thinking else EMPTY_THINK)


@dataclass(frozen=True)
class SplitResult:
    reasoning: str
    answer: str
    complete: bool   # False when a <think> block was opened but never closed


def split_reasoning(text: str) -> SplitResult:
    """Split a full response into reasoning and answer. Handles multiple blocks."""
    reasoning_parts: List[str] = []
    answer_parts: List[str] = []
    rest = text
    complete = True
    while True:
        start = rest.find(OPEN_TAG)
        if start < 0:
            answer_parts.append(rest)
            break
        answer_parts.append(rest[:start])
        after = rest[start + len(OPEN_TAG):]
        end = after.find(CLOSE_TAG)
        if end < 0:
            reasoning_parts.append(after)
            complete = False
            break
        reasoning_parts.append(after[:end])
        rest = after[end + len(CLOSE_TAG):]
    reasoning = "".join(reasoning_parts).strip()
    answer = "".join(answer_parts).strip()
    return SplitResult(reasoning=reasoning, answer=answer, complete=complete)


class ThinkStreamSplitter:
    """Feed streamed text; get (reasoning_delta, answer_delta) per chunk.

    Partial tags at a chunk edge are held back until they can be resolved, so a
    tag split across chunks is never emitted as text. Whitespace directly after a
    closing tag is dropped, matching `split_reasoning`'s stripping.
    """

    def __init__(self) -> None:
        self._in_think = False
        self._pending = ""       # text held back because it might start a tag
        self._after_close = False
        self._reasoning_started = False

    def _tag_for_state(self) -> str:
        return CLOSE_TAG if self._in_think else OPEN_TAG

    def feed(self, chunk: str) -> Tuple[str, str]:
        reasoning_out: List[str] = []
        answer_out: List[str] = []
        data = self._pending + chunk
        self._pending = ""
        i = 0
        while i < len(data):
            tag = self._tag_for_state()
            if data.startswith(tag, i):
                self._in_think = not self._in_think
                i += len(tag)
                self._after_close = not self._in_think and tag == CLOSE_TAG
                continue
            # Could the remainder be a prefix of the tag we are waiting for?
            remainder = data[i:]
            if len(remainder) < len(tag) and tag.startswith(remainder):
                self._pending = remainder
                break
            ch = data[i]
            i += 1
            if self._after_close:
                if ch in " \t\r\n":
                    continue
                self._after_close = False
            if self._in_think:
                reasoning_out.append(ch)
            else:
                answer_out.append(ch)
        return "".join(reasoning_out), "".join(answer_out)

    def finish(self) -> Tuple[str, str]:
        """Flush held-back text at end of stream. A held partial tag is plain text."""
        leftover = self._pending
        self._pending = ""
        if not leftover:
            return "", ""
        if self._in_think:
            return leftover, ""
        return "", leftover


# ---- Self-test --------------------------------------------------------------

def _stream_all(text: str, cut_points: List[int]) -> Tuple[str, str]:
    sp = ThinkStreamSplitter()
    r_parts, a_parts = [], []
    prev = 0
    for cut in cut_points + [len(text)]:
        r, a = sp.feed(text[prev:cut])
        r_parts.append(r)
        a_parts.append(a)
        prev = cut
    r, a = sp.finish()
    r_parts.append(r)
    a_parts.append(a)
    return "".join(r_parts), "".join(a_parts)


def _self_test() -> List[str]:
    failures: List[str] = []

    def check(cond: bool, msg: str) -> None:
        if not cond:
            failures.append(msg)

    # 1. Generation prefix is exact.
    check(generation_prefix(True) == "<|im_start|>assistant\n", "thinking-on prefix wrong")
    check(generation_prefix(False) == "<|im_start|>assistant\n<think>\n\n</think>\n\n",
          "thinking-off prefix wrong")

    # 2. Full split: reasoning separated, answer stripped.
    r = split_reasoning("<think>\nLet me check.\n</think>\n\nThe answer is 4.")
    check(r.reasoning == "Let me check." and r.answer == "The answer is 4." and r.complete,
          f"basic split: {r}")

    # 3. No think block: everything is answer.
    r = split_reasoning("Just an answer.")
    check(r.reasoning == "" and r.answer == "Just an answer." and r.complete, "no-think split wrong")

    # 4. Think-off model that still emits a block: block removed from answer.
    r = split_reasoning("<think>\n\n</think>\n\nDirect.")
    check(r.reasoning == "" and r.answer == "Direct.", "empty think block not removed")

    # 5. Multiple blocks: all reasoning collected, answers joined in order.
    r = split_reasoning("<think>a</think>X<think>b</think>Y")
    check(r.reasoning == "ab" and r.answer == "XY" and r.complete, f"multi-block: {r}")

    # 6. Unterminated block: reported incomplete, nothing leaks into the answer.
    r = split_reasoning("Intro <think>still reasoning")
    check(not r.complete and r.answer == "Intro" and r.reasoning == "still reasoning",
          f"unterminated: {r}")

    # 7. Streaming: tags split at every possible boundary give the same result as whole-text.
    text = "<think>\nthink a bit\n</think>\n\nFinal: 42."
    whole = split_reasoning(text)
    whole_pair = (whole.reasoning, whole.answer)
    for cut in range(len(text) + 1):
        got = _stream_all(text, [cut])
        check(got[0].strip() == whole_pair[0] and got[1].strip() == whole_pair[1],
              f"single cut at {cut}: {got} != {whole_pair}")
    # Every character as its own chunk.
    got = _stream_all(text, list(range(1, len(text))))
    check(got[0].strip() == whole_pair[0] and got[1].strip() == whole_pair[1],
          f"per-char chunks: {got}")

    # 8. A tag split across chunks is never leaked as text.
    sp = ThinkStreamSplitter()
    r1, a1 = sp.feed("Hi <thi")
    r2, a2 = sp.feed("nk>secret</think>ok")
    check("<" not in a1 + a2 and "think" not in a1 + a2, f"tag leaked: {a1!r} {a2!r}")
    check((r1 + r2) == "secret" and (a1 + a2) == "Hi ok", f"split tag parse: {r1+r2!r} {a1+a2!r}")

    # 9. A held partial that is not a tag becomes plain text on finish().
    sp = ThinkStreamSplitter()
    r, a = sp.feed("x <")
    check(a == "x " and r == "", f"partial held wrong: {a!r}")
    r2, a2 = sp.finish()
    check(a2 == "<", f"partial flush wrong: {a2!r}")

    # 10. Unterminated stream: reasoning stays reasoning.
    got = _stream_all("<think>never closed", [])
    check(got == ("never closed", ""), f"unterminated stream: {got}")

    return failures


def main(argv=None) -> int:
    failures = _self_test()
    if failures:
        for msg in failures[:20]:
            print("FAIL:", msg)
        return 1
    print("self-test checks: 10 groups passed (incl. every-boundary streaming cuts)")
    print("THINKING_TOGGLE_PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
