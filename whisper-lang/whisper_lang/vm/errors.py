"""Runtime error reporting with .wh file:line stack traces."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List


@dataclass(frozen=True)
class StackFrame:
    file: str
    line: int
    func: str


class WhisperRuntimeError(RuntimeError):
    """Runtime error carrying .wh stack frames."""

    def __init__(
        self,
        kind: str,
        message: str,
        frames: List[StackFrame] | None = None,
    ) -> None:
        super().__init__(f"{kind}: {message}")
        self.kind = kind
        self.message = message
        self.frames: List[StackFrame] = list(frames or [])


def format_runtime_error(err: WhisperRuntimeError) -> str:
    """Format a WhisperRuntimeError with .wh file:line stack frames."""
    lines = ["Traceback (most recent call last):"]
    for frame in err.frames:
        lines.append(f'  File "{frame.file}", line {frame.line}, in {frame.func}')
    lines.append(f"{err.kind}: {err.message}")
    return "\n".join(lines)
