"""Strict keyboard shortcuts for native event dispatch and browser hosts."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import re
import sys
from typing import Callable

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

_MODIFIERS = {"ctrl": "ctrl", "control": "ctrl", "alt": "alt", "option": "alt",
              "shift": "shift", "meta": "meta", "cmd": "meta", "command": "meta"}
_KEYS = {"esc": "escape", "escape": "escape", "return": "enter", "enter": "enter",
         "space": " ", "spacebar": " ", "plus": "+", "tab": "tab",
         "backspace": "backspace", "del": "delete", "delete": "delete",
         "home": "home", "end": "end", "pageup": "pageup", "pagedown": "pagedown",
         "arrowup": "arrowup", "arrowdown": "arrowdown", "arrowleft": "arrowleft",
         "arrowright": "arrowright", "insert": "insert"}


def parse_shortcut(shortcut: str) -> tuple[frozenset[str], str]:
    if not isinstance(shortcut, str) or not shortcut.strip():
        raise ValueError("shortcut must be a non-empty string")
    parts = [part.strip().lower() for part in shortcut.split("+")]
    if any(not part for part in parts):
        raise ValueError("empty shortcut component; use Plus for the + key")
    modifiers = []
    for part in parts[:-1]:
        if part not in _MODIFIERS:
            raise ValueError(f"unknown shortcut modifier: {part!r}")
        modifier = _MODIFIERS[part]
        if modifier in modifiers:
            raise ValueError(f"duplicate shortcut modifier: {modifier}")
        modifiers.append(modifier)
    key = parts[-1]
    if key in _KEYS:
        key = _KEYS[key]
    elif len(key) != 1 and not re.fullmatch(r"f(?:[1-9]|1[0-9]|2[0-4])", key):
        raise ValueError(f"unknown shortcut key: {key!r}")
    return frozenset(modifiers), key


@dataclass
class KeyboardEvent:
    key: str
    ctrl: bool = False
    alt: bool = False
    shift: bool = False
    meta: bool = False
    repeat: bool = False
    editable: bool = False
    is_composing: bool = False
    default_prevented: bool = False


@dataclass(frozen=True)
class Hotkey:
    modifiers: frozenset[str]
    key: str
    callback: Callable[[], object]
    allow_repeat: bool = False
    allow_in_inputs: bool = False

    def dispatch(self, event: KeyboardEvent) -> bool:
        if not isinstance(event, KeyboardEvent):
            raise TypeError("event must be a KeyboardEvent")
        if event.default_prevented or event.is_composing:
            return False
        if event.repeat and not self.allow_repeat:
            return False
        if event.editable and not self.allow_in_inputs:
            return False
        active = frozenset(name for name in ("ctrl", "alt", "shift", "meta")
                           if getattr(event, name))
        key = _KEYS.get(event.key.lower(), event.key.lower())
        if active != self.modifiers or key != self.key:
            return False
        event.default_prevented = True
        self.callback()
        return True


def _validate_options(allow_repeat: bool, allow_in_inputs: bool) -> None:
    if type(allow_repeat) is not bool or type(allow_in_inputs) is not bool:
        raise TypeError("hotkey flags must be booleans")


def hotkey(shortcut: str, callback: Callable[[], object], *,
           allow_repeat: bool = False, allow_in_inputs: bool = False) -> Hotkey:
    """Bind a no-argument callback; dispatch with native host KeyboardEvents."""
    modifiers, key = parse_shortcut(shortcut)
    if not callable(callback):
        raise TypeError("callback must be callable")
    _validate_options(allow_repeat, allow_in_inputs)
    return Hotkey(modifiers, key, callback, allow_repeat, allow_in_inputs)


def emit_hotkey_js(shortcut: str, callback_name: str, *,
                   allow_repeat: bool = False, allow_in_inputs: bool = False) -> str:
    """Install a browser keydown handler; expression returns an unbind function."""
    modifiers, key = parse_shortcut(shortcut)
    _validate_options(allow_repeat, allow_in_inputs)
    if not isinstance(callback_name, str) or not re.fullmatch(
        r"[A-Za-z_$][A-Za-z0-9_$]*(?:\.[A-Za-z_$][A-Za-z0-9_$]*)*", callback_name
    ):
        raise ValueError("callback_name must be a JavaScript function name or dotted path")
    modifier_checks = " || ".join(
        f"event.{name}Key !== {json.dumps(name in modifiers)}"
        for name in ("ctrl", "alt", "shift", "meta")
    )
    return (
        "(() => {\n"
        f"  const callback = {callback_name};\n"
        "  if (typeof callback !== 'function') throw new TypeError('Hotkey callback must be a function');\n"
        f"  const aliases = {json.dumps(_KEYS)};\n"
        "  const listener = event => {\n"
        "    if (event.defaultPrevented || event.isComposing) return;\n"
        + ("    if (event.repeat) return;\n" if not allow_repeat else "")
        + ("    if (event.target instanceof Element && (event.target.isContentEditable || "
           "['INPUT', 'TEXTAREA', 'SELECT'].includes(event.target.tagName))) return;\n"
           if not allow_in_inputs else "")
        + f"    if ({modifier_checks}) return;\n"
        "    const raw = event.key.toLowerCase();\n"
        f"    if ((aliases[raw] || raw) !== {json.dumps(key)}) return;\n"
        "    event.preventDefault();\n"
        "    callback();\n"
        "  };\n"
        "  document.addEventListener('keydown', listener);\n"
        "  return () => document.removeEventListener('keydown', listener);\n"
        "})()"
    )


def main() -> int:
    import pytest
    result = pytest.main([str(ROOT / "tests" / "v04" / "test_whisp_545_hotkeys.py"), "-q"])
    if result == 0:
        print("WHISP545_HOTKEYS_OK")
    return result


if __name__ == "__main__":
    raise SystemExit(main())
