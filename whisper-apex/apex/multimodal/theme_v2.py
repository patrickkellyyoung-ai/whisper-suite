"""Obsidian dark theme with custom accents, and zero white flash (APEX2-107-R2).

- OBSIDIAN is the dark palette. Every surface token is defined in one place.
- contrast_ratio() implements the WCAG 2.x formula, so accents can be checked
  against the background. An accent under 4.5:1 is refused for text use.
- css_variables() emits :root custom properties for a theme.
- preflight_script() is an inline script for <head>. It runs before first
  paint, reads the saved choice, and sets the page background to the matching
  color. That is what prevents the white flash: the background is dark before
  any stylesheet or body content renders.
"""

from __future__ import annotations

import json
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Tuple

_HEX = re.compile(r"^#([0-9a-fA-F]{6})$")
MIN_TEXT_CONTRAST = 4.5

ERR_BAD_HEX = "bad_hex"
ERR_LOW_CONTRAST = "low_contrast"


class ThemeError(Exception):
    def __init__(self, code: str, message: str):
        super().__init__(f"{code}: {message}")
        self.code = code
        self.message = message


def parse_hex(value: str) -> Tuple[int, int, int]:
    if not isinstance(value, str) or not _HEX.match(value):
        raise ThemeError(ERR_BAD_HEX, f"{value!r} is not a #RRGGBB colour")
    v = value[1:]
    return int(v[0:2], 16), int(v[2:4], 16), int(v[4:6], 16)


def _linear(channel: int) -> float:
    c = channel / 255.0
    return c / 12.92 if c <= 0.03928 else ((c + 0.055) / 1.055) ** 2.4


def relative_luminance(hex_color: str) -> float:
    r, g, b = parse_hex(hex_color)
    return 0.2126 * _linear(r) + 0.7152 * _linear(g) + 0.0722 * _linear(b)


def contrast_ratio(a: str, b: str) -> float:
    la, lb = relative_luminance(a), relative_luminance(b)
    hi, lo = max(la, lb), min(la, lb)
    return (hi + 0.05) / (lo + 0.05)


@dataclass(frozen=True)
class Theme:
    name: str
    background: str
    surface: str
    text: str
    muted: str
    accent: str

    def validate(self) -> None:
        for field_name in ("background", "surface", "text", "muted", "accent"):
            parse_hex(getattr(self, field_name))
        if contrast_ratio(self.text, self.background) < MIN_TEXT_CONTRAST:
            raise ThemeError(ERR_LOW_CONTRAST, "text does not reach 4.5:1 on background")
        if contrast_ratio(self.accent, self.background) < MIN_TEXT_CONTRAST:
            raise ThemeError(ERR_LOW_CONTRAST,
                             f"accent {self.accent} is under 4.5:1 on the background")


OBSIDIAN = Theme(
    name="obsidian",
    background="#0b0c10",
    surface="#15171e",
    text="#e6e8ee",
    muted="#9aa0ad",
    accent="#7aa2f7",
)


def with_accent(theme: Theme, accent: str) -> Theme:
    """A copy of the theme with a custom accent. Refused if the accent fails contrast."""
    candidate = Theme(name=f"{theme.name}+accent", background=theme.background, surface=theme.surface,
                      text=theme.text, muted=theme.muted, accent=accent)
    candidate.validate()
    return candidate


def css_variables(theme: Theme) -> str:
    theme.validate()
    return (
        ":root {\n"
        f"  --bg: {theme.background};\n"
        f"  --surface: {theme.surface};\n"
        f"  --text: {theme.text};\n"
        f"  --muted: {theme.muted};\n"
        f"  --accent: {theme.accent};\n"
        f"  color-scheme: dark;\n"
        "}\n"
        f"html, body {{ background: {theme.background}; }}\n"
    )


def preflight_script(theme: Theme, storage_key: str = "apex-theme") -> str:
    """Inline <head> script: sets the background before first paint, from the saved choice."""
    theme.validate()
    payload = json.dumps({"dark": theme.background, "light": "#ffffff"})
    key = json.dumps(storage_key)
    return (
        "<script>(function(){try{var k=" + key + ";var s=localStorage.getItem(k);"
        "var dark=s!=='light';var c=" + payload + ";"
        "var bg=dark?c.dark:c.light;document.documentElement.style.background=bg;"
        "document.documentElement.setAttribute('data-theme',dark?'dark':'light');"
        "}catch(e){document.documentElement.style.background='" + theme.background + "';}})();</script>"
    )


def main() -> int:
    """Run the APEX2-107-R2 suite and print the pass token only after pytest succeeds."""
    import subprocess

    suite = Path(__file__).resolve().parents[2] / "tests" / "test_apex2_107_theme.py"
    res = subprocess.run([sys.executable, "-m", "pytest", "-q", str(suite)],
                         capture_output=True, text=True)
    print(res.stdout[-600:])
    if res.returncode != 0:
        print(res.stderr[-600:], file=sys.stderr)
        return 1
    print("APEX2-107-R2 PASS: obsidian dark theme and accent contrast verified")
    return 0


if __name__ == "__main__":
    sys.exit(main())
