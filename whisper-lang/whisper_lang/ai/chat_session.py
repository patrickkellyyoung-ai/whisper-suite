"""WHISP-348: Conversational `ChatSession` with history, system persona & token window."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, List


@dataclass(frozen=True)
class ChatMessage:
    role: str
    content: str

    def approx_tokens(self) -> int:
        return max(1, len(self.content) // 4 + 1)


class ChatSession:
    """Manages multi-turn conversation history within a bounded token window."""

    def __init__(
        self,
        system_persona: str = "You are a helpful Whisper assistant.",
        max_tokens: int = 2048,
        responder: Callable[[List[ChatMessage]], str] | None = None,
    ) -> None:
        self.system_persona = system_persona
        self.max_tokens = max_tokens
        self.responder = responder or (lambda msgs: f"echo:{msgs[-1].content}")
        self.history: List[ChatMessage] = []

    def _trim_to_window(self) -> None:
        sys_tokens = ChatMessage("system", self.system_persona).approx_tokens()
        budget = max(0, self.max_tokens - sys_tokens)
        kept: List[ChatMessage] = []
        used = 0
        for msg in reversed(self.history):
            t = msg.approx_tokens()
            if used + t > budget:
                break
            kept.append(msg)
            used += t
        self.history = list(reversed(kept))

    def send(self, user_text: str) -> str:
        self.history.append(ChatMessage("user", user_text))
        self._trim_to_window()
        full_context = [ChatMessage("system", self.system_persona), *self.history]
        reply = self.responder(full_context)
        self.history.append(ChatMessage("assistant", reply))
        self._trim_to_window()
        return reply
