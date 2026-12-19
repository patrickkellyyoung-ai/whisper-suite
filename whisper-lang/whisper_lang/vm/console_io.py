"""WHISP-060: Console I/O & string interpolation runtime."""

from __future__ import annotations

import io
import re
import sys
from typing import Any, Dict, TextIO


class InterpolationError(ValueError):
    """Raised when string interpolation references an unknown variable or invalid syntax."""


class ConsoleIO:
    """Provides print(), input(), format(), and {var} string interpolation."""

    def __init__(self, stdout: TextIO | None = None, stdin: TextIO | None = None) -> None:
        self.stdout: TextIO = stdout if stdout is not None else sys.stdout
        self.stdin: TextIO = stdin if stdin is not None else sys.stdin

    def wh_print(self, *args: Any, sep: str = " ", end: str = "\n") -> str:
        text = sep.join(str(a) for a in args) + end
        self.stdout.write(text)
        self.stdout.flush()
        return text

    def wh_input(self, prompt: str = "") -> str:
        if prompt:
            self.stdout.write(prompt)
            self.stdout.flush()
        line = self.stdin.readline()
        return line.rstrip("\r\n")

    def wh_format(self, template: str, *args: Any, **kwargs: Any) -> str:
        try:
            return template.format(*args, **kwargs)
        except (KeyError, IndexError, ValueError) as exc:
            raise InterpolationError(f"Format error: {exc}") from exc

    def interpolate(self, template: str, env: Dict[str, Any]) -> str:
        pattern = re.compile(r"\{([A-Za-z_][A-Za-z0-9_]*)\}")

        def _replace(match: re.Match[str]) -> str:
            name = match.group(1)
            if name not in env:
                raise InterpolationError(f"Undefined interpolation variable: {name}")
            return str(env[name])

        return pattern.sub(_replace, template)
