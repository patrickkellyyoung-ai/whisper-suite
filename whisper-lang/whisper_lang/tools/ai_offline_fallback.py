"""WHISP-392: Offline fallback templates when no AI server is running."""

from __future__ import annotations

from typing import Dict


OFFLINE_TEMPLATES: Dict[str, str] = {
    "explain": "Offline mode: AST/regex summary generated locally without an AI server.",
    "fix": "Offline mode: Apply deterministic lint/syntax quick-fix rules.",
    "doc": "Offline mode: Generated structural `///` doc comments from function signatures.",
    "ask": "Offline mode: Answered from local Whisper docs index.",
}


def get_offline_fallback(command: str, detail: str = "") -> str:
    base = OFFLINE_TEMPLATES.get(command, "Offline mode: AI server unavailable; using local fallback.")
    return f"{base} {detail}".strip()
