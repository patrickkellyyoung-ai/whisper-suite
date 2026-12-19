"""WHISP-384: Plain-English error translator for non-programmers (`--friendly`)."""

from __future__ import annotations

from typing import Dict


FRIENDLY_EXPLANATIONS: Dict[str, str] = {
    "E0001": "You have an extra closing bracket `}` or parenthesis `)` that doesn't match an opening one.",
    "E0002": "You forgot to close a `{` block or `(` group before the end of the file.",
    "E0003": "You passed the wrong number of inputs to a function.",
    "E0004": "You used a name that hasn't been created yet — check for a typo or add `let`.",
}


def translate_error(code: str, raw_message: str) -> str:
    base = FRIENDLY_EXPLANATIONS.get(
        code,
        "Something in this line didn't match what Whisper expected.",
    )
    return f"{base} (Details: {raw_message})"
