"""Exact currency math in integer cents."""

from __future__ import annotations

import sys

if sys.path and sys.path[0].replace("\\", "/").endswith("stdlib"):
    sys.path.pop(0)

from dataclasses import dataclass
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))


@dataclass(frozen=True)
class Ok:
    value: object

    def format(self) -> str:
        return f"ok({self.value})"


@dataclass(frozen=True)
class Err:
    code: str
    message: str

    def format(self) -> str:
        return f"error({self.code})"


@dataclass(frozen=True)
class Money:
    cents: int
    currency: str

    def format(self) -> str:
        sign = "-" if self.cents < 0 else ""
        absolute = abs(self.cents)
        return f"{sign}{absolute // 100}.{absolute % 100:02d} {self.currency}"


def _check_currency(currency: str) -> Err | None:
    if not currency or not currency.isalpha() or len(currency) != 3:
        return Err("currency", "currency must be a 3-letter code")
    return None


def parse(text: str, currency: str) -> Ok | Err:
    bad = _check_currency(currency)
    if bad:
        return bad
    body = text.strip()
    sign = 1
    if body.startswith("-"):
        sign = -1
        body = body[1:]
    if body.count(".") > 1 or not body or body.startswith("."):
        return Err("format", f"not a money amount: {text}")
    whole, _, frac = body.partition(".")
    if not whole.isdigit() or (frac and not frac.isdigit()):
        return Err("format", f"not a money amount: {text}")
    if len(frac) > 2:
        return Err("precision", "more than two decimal places")
    frac = (frac + "00")[:2]
    cents = sign * (int(whole) * 100 + int(frac))
    return Ok(Money(cents, currency.upper()))


def add(left: Money, right: Money) -> Ok | Err:
    if left.currency != right.currency:
        return Err("currency", f"{left.currency} != {right.currency}")
    return Ok(Money(left.cents + right.cents, left.currency))


def sub(left: Money, right: Money) -> Ok | Err:
    if left.currency != right.currency:
        return Err("currency", f"{left.currency} != {right.currency}")
    return Ok(Money(left.cents - right.cents, left.currency))


def main() -> None:
    a = parse("0.10", "usd")
    b = parse("0.20", "USD")
    total = add(a.value, b.value)
    if not isinstance(total, Ok) or total.value.cents != 30:
        raise SystemExit(f"drift {total}")
    if total.value.format() != "0.30 USD":
        raise SystemExit(total.value.format())
    if not isinstance(parse("1.235", "USD"), Err):
        raise SystemExit("extra precision accepted")
    mixed = add(parse("1.00", "USD").value, parse("1.00", "EUR").value)
    if not isinstance(mixed, Err) or mixed.code != "currency":
        raise SystemExit("mixed currency accepted")
    owed = sub(parse("1.00", "USD").value, parse("1.25", "USD").value)
    if owed.value.format() != "-0.25 USD":
        raise SystemExit(owed.value.format())
    print("cents=30 format=0.30 USD mixed=rejected")
    print("WHISP-330_OK")
    print("PASS")


if __name__ == "__main__":
    main()
