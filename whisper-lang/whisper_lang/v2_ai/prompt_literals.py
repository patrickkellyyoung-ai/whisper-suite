"""Compile and render Whisper prompt literals with explicit typed slots."""
from __future__ import annotations

import ast
import json
import math
import sys
from dataclasses import dataclass
from pathlib import Path
from string import Formatter
from typing import Mapping

if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

_TYPES = {"str": str, "int": int, "float": float, "bool": bool}
_TYPE_NAMES = frozenset((*_TYPES, "json"))


class PromptLiteralError(ValueError):
    """A template uses invalid syntax or incompatible interpolation values."""


@dataclass(frozen=True)
class PromptSlot:
    name: str
    type_name: str


@dataclass(frozen=True)
class PromptTemplate:
    parts: tuple[str | PromptSlot, ...]

    def check_types(self, scope: Mapping[str, str]) -> None:
        """Check slots against the language's local variable type environment."""
        for part in self.parts:
            if isinstance(part, PromptSlot) and scope.get(part.name) != part.type_name:
                raise PromptLiteralError(
                    f"Slot {part.name!r} expects {part.type_name}, got {scope.get(part.name, 'unbound')}"
                )

    def render(self, scope: Mapping[str, object]) -> str:
        output = []
        for part in self.parts:
            if isinstance(part, str):
                output.append(part)
                continue
            if part.name not in scope:
                raise PromptLiteralError(f"Missing prompt slot {part.name!r}")
            value = scope[part.name]
            if part.type_name in _TYPES and type(value) is not _TYPES[part.type_name]:
                raise PromptLiteralError(
                    f"Slot {part.name!r} expects {part.type_name}, got {type(value).__name__}"
                )
            if isinstance(value, str) and part.type_name == "str":
                output.append(value)
            elif part.type_name == "float" and isinstance(value, float) and not math.isfinite(value):
                raise PromptLiteralError(f"Slot {part.name!r} expects a finite float")
            else:
                try:
                    output.append(json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(",", ":")))
                except (TypeError, ValueError) as exc:
                    raise PromptLiteralError(f"Slot {part.name!r} is not JSON-serializable: {exc}") from exc
        return "".join(output)


def parse_prompt_template(literal: str) -> PromptTemplate:
    """Parse a quoted literal with ``{name:type}`` slots and doubled literal braces."""
    try:
        text = ast.literal_eval(literal)
    except (ValueError, SyntaxError) as exc:
        raise PromptLiteralError("Invalid quoted prompt literal") from exc
    if not isinstance(text, str):
        raise PromptLiteralError("Prompt literal requires a quoted string")
    try:
        fields = tuple(Formatter().parse(text))
    except ValueError as exc:
        raise PromptLiteralError(f"Invalid prompt template: {exc}") from exc

    parts: list[str | PromptSlot] = []
    seen: dict[str, str] = {}
    for text, name, type_name, conversion in fields:
        if text:
            parts.append(text)
        if name is None:
            continue
        if not name.isidentifier() or conversion is not None or type_name not in _TYPE_NAMES:
            raise PromptLiteralError("Prompt slots require {name:type} with str, int, float, bool, or json")
        previous = seen.setdefault(name, type_name)
        if previous != type_name:
            raise PromptLiteralError(f"Conflicting types for prompt slot {name!r}: {previous} and {type_name}")
        parts.append(PromptSlot(name, type_name))
    return PromptTemplate(tuple(parts))


def main() -> int:
    import pytest

    tests = Path(__file__).with_name("test_whisp2_009_prompt_literals.py")
    result = pytest.main([str(tests), "-q", "-p", "no:cacheprovider"])
    if result == pytest.ExitCode.OK:
        print("WHISP2-009-R2 PROMPT LITERALS PASSED")
    return int(result)


if __name__ == "__main__":
    raise SystemExit(main())
