"""Token-budgeted context assembly for Whisper APEX."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable


@dataclass
class ContextMessage:
    """Single message candidate for context assembly."""

    role: str
    content: str
    pinned: bool = False


class ContextAssembler:
    """Assemble conversation messages within a strict token budget."""

    def __init__(self, token_counter: Callable[[str], int] | None = None) -> None:
        self._count = token_counter or (lambda s: max(1, (len(s) + 3) // 4))

    def assemble(
        self,
        messages: list[ContextMessage],
        max_tokens: int,
        system_prompt: str = "",
    ) -> list[ContextMessage]:
        """Return messages fitting within max_tokens, preserving system & pinned items and recency."""
        if max_tokens <= 0:
            return []

        used = 0
        result_head: list[ContextMessage] = []
        if system_prompt:
            sys_msg = ContextMessage(role="system", content=system_prompt, pinned=True)
            cost = self._count(sys_msg.content)
            if cost <= max_tokens:
                result_head.append(sys_msg)
                used += cost

        pinned = [m for m in messages if m.pinned]
        unpinned = [m for m in messages if not m.pinned]

        kept_pinned: list[ContextMessage] = []
        for m in pinned:
            c = self._count(m.content)
            if used + c <= max_tokens:
                kept_pinned.append(m)
                used += c

        kept_recent: list[ContextMessage] = []
        for m in reversed(unpinned):
            c = self._count(m.content)
            if used + c <= max_tokens:
                kept_recent.append(m)
                used += c
        kept_recent.reverse()

        return result_head + kept_pinned + kept_recent


def main() -> int:
    asm = ContextAssembler(token_counter=lambda s: len(s.split()))
    msgs = [
        ContextMessage("user", "old message one two three four"),
        ContextMessage("assistant", "old reply one two three four"),
        ContextMessage("user", "pinned rule", pinned=True),
        ContextMessage("user", "latest question"),
    ]
    out = asm.assemble(msgs, max_tokens=6, system_prompt="sys")
    contents = [m.content for m in out]
    assert "sys" in contents
    assert "pinned rule" in contents
    assert "latest question" in contents
    assert "old message one two three four" not in contents
    print("APEX_102_PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
