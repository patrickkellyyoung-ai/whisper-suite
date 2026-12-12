"""Mutation anti-cheat runner for Whisper ATLAS."""
from __future__ import annotations

from tests.test_frenzy1_audit import main


def run_audit() -> int:
    """Execute the Frenzy 1 authenticity & anti-cheat audit."""
    return main()


if __name__ == "__main__":
    raise SystemExit(run_audit())
