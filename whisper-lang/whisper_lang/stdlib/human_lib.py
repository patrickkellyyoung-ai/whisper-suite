"""Human-readable bytes, durations, and numbers (WHISP-587)."""
from __future__ import annotations

import sys

if __name__ == "__main__" and sys.path:
    sys.path.pop(0)

from typing import Optional, Sequence


class HumanError(ValueError):
    pass


_UNITS = ("B", "KB", "MB", "GB", "TB", "PB")


def _trim(value: float) -> str:
    text = f"{value:.2f}"
    if "." in text:
        text = text.rstrip("0").rstrip(".")
    return text


def human_bytes(num: float) -> str:
    if isinstance(num, bool) or not isinstance(num, (int, float)):
        raise HumanError("byte count must be a number")
    if num < 0:
        raise HumanError("byte count must be >= 0")
    value = float(num)
    for unit in _UNITS:
        if value < 1024 or unit == _UNITS[-1]:
            if unit == "B":
                return f"{int(value)} B"
            return f"{_trim(value)} {unit}"
        value /= 1024
    return f"{_trim(value)} PB"


def human_duration(seconds: float) -> str:
    if isinstance(seconds, bool) or not isinstance(seconds, (int, float)):
        raise HumanError("duration must be a number of seconds")
    if seconds < 0:
        raise HumanError("duration must be >= 0")
    whole = int(seconds)
    hours, rem = divmod(whole, 3600)
    minutes, secs = divmod(rem, 60)
    parts = []
    if hours:
        parts.append(f"{hours}h")
    if minutes:
        parts.append(f"{minutes}m")
    if secs or not parts:
        parts.append(f"{secs}s")
    return " ".join(parts)


def human_number(num: float) -> str:
    if isinstance(num, bool) or not isinstance(num, (int, float)):
        raise HumanError("number must be int or float")
    if isinstance(num, float) and num != int(num):
        sign = "-" if num < 0 else ""
        whole, frac = f"{abs(num):,.2f}".split(".")
        return f"{sign}{whole}.{frac.rstrip('0')}"
    sign = "-" if num < 0 else ""
    return sign + f"{abs(int(num)):,}"


def _self_test() -> None:
    assert human_bytes(0) == "0 B"
    assert human_bytes(1023) == "1023 B"
    assert human_bytes(1024) == "1 KB"
    assert human_bytes(5.97 * 1024 ** 3) == "5.97 GB"
    assert human_duration(134) == "2m 14s"
    assert human_duration(3661) == "1h 1m 1s"
    assert human_duration(0) == "0s"
    assert human_number(1234567) == "1,234,567"
    assert human_number(-1200) == "-1,200"
    try:
        human_bytes(-1)
        raise AssertionError("negative bytes must fail")
    except HumanError:
        pass
    try:
        human_duration(-5)
        raise AssertionError("negative duration must fail")
    except HumanError:
        pass
    print("WHISP_587_OK")


def main(argv: Optional[Sequence[str]] = None) -> int:
    if argv is None and len(sys.argv) == 1:
        _self_test()
        return 0
    raise SystemExit("human_lib.py runs its self-test with no arguments")


if __name__ == "__main__":
    raise SystemExit(main())
