"""WHISP-229: Numeric tower (`Int`, `Float`, `Decimal`, `BigInt`, `_` separators)."""
from __future__ import annotations

from decimal import Decimal, InvalidOperation


def parse_number(literal: str) -> int | float | Decimal:
    """Parse Whisper numeric literals including `_` separators, hex/bin/oct, and `d` Decimal suffix."""
    raw = literal.strip()
    if not raw:
        raise ValueError("empty numeric literal")

    if raw.endswith(("d", "D")) and not raw.lower().startswith("0x"):
        cleaned = raw[:-1].replace("_", "")
        try:
            return Decimal(cleaned)
        except InvalidOperation as exc:
            raise ValueError(f"invalid Decimal literal: {literal!r}") from exc

    cleaned = raw.replace("_", "")
    lower = cleaned.lower()
    if lower.startswith(("0x", "-0x", "+0x")):
        return int(cleaned, 16)
    if lower.startswith(("0b", "-0b", "+0b")):
        return int(cleaned, 2)
    if lower.startswith(("0o", "-0o", "+0o")):
        return int(cleaned, 8)
    if "." in cleaned or "e" in lower:
        return float(cleaned)
    return int(cleaned, 10)


def safe_div(a: int | float | Decimal, b: int | float | Decimal, default: int | float | Decimal | None = None):
    """Safe division returning `default` (or raising ZeroDivisionError if default is None) on zero divisor."""
    if b == 0:
        if default is not None:
            return default
        raise ZeroDivisionError("division by zero")
    return a / b


def safe_floordiv(a: int, b: int, default: int | None = None) -> int:
    if b == 0:
        if default is not None:
            return default
        raise ZeroDivisionError("integer division by zero")
    return a // b
