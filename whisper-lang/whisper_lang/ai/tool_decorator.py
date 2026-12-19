"""WHISP-347: First-class `@tool` decorator exposing `.wh` functions to AI agents."""

from __future__ import annotations

import inspect
from typing import Any, Callable, Dict, TypeVar

F = TypeVar("F", bound=Callable[..., Any])


def tool(name: str | None = None, description: str = "") -> Callable[[F], F]:
    """Attach JSON-schema tool metadata to a Whisper-exposed Python/VM function."""

    def decorator(fn: F) -> F:
        sig = inspect.signature(fn)
        properties: Dict[str, Dict[str, str]] = {}
        required = []
        for pname, param in sig.parameters.items():
            ann = param.annotation
            ptype = "string"
            if ann in (int, "int", "i64"):
                ptype = "integer"
            elif ann in (float, "float", "f64"):
                ptype = "number"
            elif ann in (bool, "bool"):
                ptype = "boolean"
            properties[pname] = {"type": ptype}
            if param.default is inspect.Parameter.empty:
                required.append(pname)

        fn.__whisper_tool__ = {  # type: ignore[attr-defined]
            "name": name or fn.__name__,
            "description": description or (fn.__doc__ or "").strip(),
            "parameters": {
                "type": "object",
                "properties": properties,
                "required": required,
            },
        }
        return fn

    return decorator
