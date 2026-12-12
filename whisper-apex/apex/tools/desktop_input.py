"""APEX-044: Controlled desktop input adapter with explicit approval, bounds, and dry-run."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, List, Optional


class InputDeniedError(PermissionError):
    """Raised when an input action is denied by policy or approval callback."""


@dataclass(frozen=True)
class InputEvent:
    kind: str
    x: Optional[int] = None
    y: Optional[int] = None
    text: Optional[str] = None
    dry_run: bool = True


@dataclass
class DesktopInputAdapter:
    screen_width: int = 1920
    screen_height: int = 1080
    dry_run: bool = True
    approval_cb: Optional[Callable[[str], bool]] = None
    history: List[InputEvent] = field(default_factory=list)

    def _authorize(self, action_desc: str) -> None:
        if self.approval_cb is None or not self.approval_cb(action_desc):
            raise InputDeniedError(f"Desktop input not approved: {action_desc}")

    def _check_coords(self, x: int, y: int) -> None:
        if not (0 <= x < self.screen_width and 0 <= y < self.screen_height):
            raise ValueError(
                f"Coordinates ({x}, {y}) out of bounds [0..{self.screen_width}, 0..{self.screen_height}]"
            )

    def move_pointer(self, x: int, y: int) -> InputEvent:
        self._check_coords(x, y)
        self._authorize(f"move_pointer({x}, {y})")
        ev = InputEvent(kind="move", x=x, y=y, dry_run=self.dry_run)
        self.history.append(ev)
        return ev

    def click(self, x: int, y: int) -> InputEvent:
        self._check_coords(x, y)
        self._authorize(f"click({x}, {y})")
        ev = InputEvent(kind="click", x=x, y=y, dry_run=self.dry_run)
        self.history.append(ev)
        return ev

    def type_text(self, text: str) -> InputEvent:
        self._authorize(f"type_text({len(text)} chars)")
        ev = InputEvent(kind="type", text=text, dry_run=self.dry_run)
        self.history.append(ev)
        return ev
