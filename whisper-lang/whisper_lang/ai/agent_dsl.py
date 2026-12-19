"""WHISP-346: First-class `agent Name:` block syntax & tool-calling loop."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List


@dataclass
class AgentTurn:
    role: str
    content: str
    tool_name: str | None = None


class WhisperAgent:
    """Executes an `agent Name:` block with registered tools and bounded tool-calling loop."""

    def __init__(
        self,
        name: str,
        system_prompt: str,
        model_fn: Callable[[List[AgentTurn]], Dict[str, Any]],
        max_steps: int = 8,
    ) -> None:
        self.name = name
        self.system_prompt = system_prompt
        self.model_fn = model_fn
        self.max_steps = max_steps
        self.tools: Dict[str, Callable[..., Any]] = {}

    def register_tool(self, name: str, fn: Callable[..., Any]) -> None:
        self.tools[name] = fn

    def run(self, user_input: str) -> str:
        history: List[AgentTurn] = [
            AgentTurn(role="system", content=self.system_prompt),
            AgentTurn(role="user", content=user_input),
        ]
        for _ in range(self.max_steps):
            step = self.model_fn(history)
            if "tool" in step:
                tname = step["tool"]
                args = step.get("args", {})
                if tname not in self.tools:
                    raise KeyError(f"Agent '{self.name}' called unknown tool '{tname}'")
                result = self.tools[tname](**args)
                history.append(AgentTurn(role="tool", content=str(result), tool_name=tname))
                continue
            return str(step.get("final", ""))
        raise RuntimeError(f"Agent '{self.name}' exceeded max_steps={self.max_steps}")
