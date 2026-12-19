"""ANSI terminal styling with NO_COLOR and live stdout/TTY detection."""
from __future__ import annotations

import sys

if __package__ in (None, ""):
    sys.path.pop(0)

import os
import re
from pathlib import Path
from typing import Mapping, TextIO

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))


_CODES = {"bold": 1, "dim": 2, "italic": 3, "underline": 4,
          "black": 30, "red": 31, "green": 32, "yellow": 33,
          "blue": 34, "magenta": 35, "cyan": 36, "white": 37}
_RESET = "\x1b[0m"
_ANSI = re.compile(r"\x1b\][^\x07\x1b]*(?:\x07|\x1b\\)|\x1b\[[0-?]*[ -/]*[@-~]|\x1b[@-_]")


def strip(text: str) -> str:
    if not isinstance(text, str):
        raise TypeError("Styled text must be a string")
    return _ANSI.sub("", text)


def supports_color(stream: TextIO | None = None, *, environ: Mapping[str, str] | None = None) -> bool:
    environment = os.environ if environ is None else environ
    if environment.get("NO_COLOR", "") or environment.get("TERM", "").lower() == "dumb":
        return False
    destination = sys.stdout if stream is None else stream
    isatty = getattr(destination, "isatty", None)
    return bool(isatty()) if callable(isatty) else False


def style(text: str, *styles: str, enabled: bool | None = None, stream: TextIO | None = None) -> str:
    """Render requested SGR styles; explicit enabling never overrides NO_COLOR.

    With enabled=None, redirected output is always plain. Existing ANSI in text
    is removed in plain mode, including nested styling from an earlier context.
    """
    if not isinstance(text, str):
        raise TypeError("Styled text must be a string")
    if enabled is not None and type(enabled) is not bool:
        raise TypeError("enabled must be boolean or None")
    if any(not isinstance(name, str) or name not in _CODES for name in styles):
        raise ValueError("Unknown terminal style")
    if os.environ.get("NO_COLOR", ""):
        active = False
    else:
        active = supports_color(stream) if enabled is None else enabled
    if not active:
        return strip(text)
    if not styles or not text:
        return text
    prefix = "\x1b[" + ";".join(str(_CODES[name]) for name in dict.fromkeys(styles)) + "m"
    return prefix + text.replace(_RESET, _RESET + prefix) + _RESET


def red(text: str, **options) -> str:
    return style(text, "red", **options)


def green(text: str, **options) -> str:
    return style(text, "green", **options)


def yellow(text: str, **options) -> str:
    return style(text, "yellow", **options)


def blue(text: str, **options) -> str:
    return style(text, "blue", **options)


def cyan(text: str, **options) -> str:
    return style(text, "cyan", **options)


def bold(text: str, **options) -> str:
    return style(text, "bold", **options)


def underline(text: str, **options) -> str:
    return style(text, "underline", **options)


EXPORTS = {"style": style, "red": red, "green": green, "yellow": yellow,
           "blue": blue, "cyan": cyan, "bold": bold, "underline": underline,
           "strip": strip, "supports_color": supports_color}


def main() -> int:
    import pytest

    result = pytest.main([str(Path(__file__).resolve().parents[2] / "tests" / "v02" /
                              "test_whisp_316_color.py"), "-q", "-s"])
    if result == 0:
        print("WHISP-316 PASS: ANSI styles, NO_COLOR, real piped child output and .wh imports")
    return int(result)


if __name__ == "__main__":
    raise SystemExit(main())
