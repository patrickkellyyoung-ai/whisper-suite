"""Tests for typed structured AI `ask "..." -> Type` (WHISP-342)."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from whisper_lang.ai.structured_ask import (
    StructuredAskError,
    StructuredSchema,
    structured_ask,
)


def test_structured_ask_retries_and_validates() -> None:
    schema = StructuredSchema(name="Invoice", fields={"id": str, "amount": float, "paid": bool})
    replies = iter(
        [
            "not json at all",
            '{"id": "INV-1", "amount": 42, "paid": true}',
        ]
    )
    res = structured_ask("Parse invoice", schema, lambda _p: next(replies), max_retries=2)
    assert res.attempts == 2
    assert res.value == {"id": "INV-1", "amount": 42.0, "paid": True}


def test_structured_ask_raises_after_exhausting_retries() -> None:
    schema = StructuredSchema(name="User", fields={"name": str, "age": int})
    with pytest.raises(StructuredAskError, match="Failed after 2 attempts"):
        structured_ask("Get user", schema, lambda _p: '{"name": "Ada"}', max_retries=1)
