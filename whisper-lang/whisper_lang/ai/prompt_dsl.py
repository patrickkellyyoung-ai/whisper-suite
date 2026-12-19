"""WHISP-352: Prompt template DSL with typed variables & few-shot blocks."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Tuple


@dataclass
class PromptTemplate:
    template: str
    var_types: Dict[str, type] = field(default_factory=dict)
    few_shots: List[Tuple[str, str]] = field(default_factory=list)

    def add_example(self, user_input: str, expected_output: str) -> None:
        self.few_shots.append((user_input, expected_output))

    def render(self, **kwargs: Any) -> str:
        for name, expected_type in self.var_types.items():
            if name not in kwargs:
                raise KeyError(f"Missing prompt variable: {name}")
            if not isinstance(kwargs[name], expected_type):
                raise TypeError(
                    f"Prompt variable '{name}' expected {expected_type.__name__}, "
                    f"got {type(kwargs[name]).__name__}"
                )

        def _repl(match: re.Match[str]) -> str:
            key = match.group(1)
            if key not in kwargs:
                raise KeyError(f"Missing prompt variable: {key}")
            return str(kwargs[key])

        rendered_body = re.sub(r"\{\{\s*([A-Za-z_][A-Za-z0-9_]*)\s*\}\}", _repl, self.template)
        if not self.few_shots:
            return rendered_body
        shots = "\n\n".join(f"Input: {u}\nOutput: {a}" for u, a in self.few_shots)
        return f"{shots}\n\n{rendered_body}"
