"""WHISP-480: Built-in sleek dark/light themes & custom CSS tokens for `whisper serve`.

Provides a theme system with dark/light modes, custom CSS tokens, and
CSS variable generation for styling Whisper web applications.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Optional


@dataclass
class Theme:
    """A theme with named CSS tokens."""

    name: str
    tokens: Dict[str, str] = field(default_factory=dict)

    def to_css(self) -> str:
        """Render tokens as CSS custom properties."""
        lines = [f":root {{"]
        for key, value in self.tokens.items():
            lines.append(f"  --wh-{key}: {value};")
        lines.append("}")
        return "\n".join(lines)


# Default token keys every theme should define
CSS_TOKENS = ("bg", "fg", "accent", "border")


# Built-in themes
_DARK_TOKENS = {
    "bg": "#1a1a2e",
    "fg": "#eaeaea",
    "accent": "#4a7bd1",
    "border": "#333",
}

_LIGHT_TOKENS = {
    "bg": "#f8fafc",
    "fg": "#1e293b",
    "accent": "#2563eb",
    "border": "#cbd5e1",
}


class ThemeManager:
    """Manages theme registration and switching."""

    def __init__(self) -> None:
        self.themes: Dict[str, Theme] = {
            "dark": Theme(name="dark", tokens=_DARK_TOKENS.copy()),
            "light": Theme(name="light", tokens=_LIGHT_TOKENS.copy()),
        }
        self._current = "dark"

    @property
    def current_theme(self) -> Theme:
        return self.themes[self._current]

    def set_theme(self, name: str) -> None:
        if name not in self.themes:
            raise KeyError(f"Theme '{name}' not registered")
        self._current = name

    def register_theme(self, theme: Theme) -> None:
        self.themes[theme.name] = theme


# Global manager instance
_default_manager = ThemeManager()


def get_theme() -> Theme:
    """Return the currently active theme."""
    return _default_manager.current_theme


def set_theme(name: str) -> None:
    """Switch the active theme by name."""
    _default_manager.set_theme(name)


def register_theme(theme: Theme) -> None:
    """Register a custom theme globally."""
    _default_manager.register_theme(theme)


__all__ = [
    "Theme",
    "ThemeManager",
    "CSS_TOKENS",
    "get_theme",
    "set_theme",
    "register_theme",
]
