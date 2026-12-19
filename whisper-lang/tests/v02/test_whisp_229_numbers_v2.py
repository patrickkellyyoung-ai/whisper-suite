"""WHISP-229: Tests for numeric tower (`Int`, `Float`, `Decimal`, `BigInt`, `_` separators)."""
from __future__ import annotations

import sys
from decimal import Decimal
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from whisper_lang.vm.numbers_v2 import parse_number, safe_div, safe_floordiv


def test_literals_and_separators() -> None:
    assert parse_number("1_000_000") == 1000000
    assert parse_number("0xFF_FF") == 65535
    assert parse_number("0b1010_0101") == 165
    assert parse_number("0o755") == 493
    assert parse_number("3.14_15") == 3.1415


def test_exact_decimal_financial_math() -> None:
    a = parse_number("0.1d")
    b = parse_number("0.2d")
    assert isinstance(a, Decimal) and isinstance(b, Decimal)
    assert a + b == Decimal("0.3")
    big = parse_number("999_999_999_999_999_999_999_999_999")
    assert big == 999999999999999999999999999


def test_safe_division() -> None:
    assert safe_div(10, 2) == 5.0
    assert safe_div(10, 0, default=0.0) == 0.0
    assert safe_floordiv(10, 0, default=-1) == -1
    try:
        safe_div(10, 0)
        raise AssertionError("expected ZeroDivisionError")
    except ZeroDivisionError:
        pass


def main() -> int:
    test_literals_and_separators()
    test_exact_decimal_financial_math()
    test_safe_division()
    print("WHISP-229 PASS: numeric tower, separators, hex/bin/oct & exact Decimal verified")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
