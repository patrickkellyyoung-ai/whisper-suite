"""WHISP-587: bytes, durations, and numbers render in human form."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from whisper_lang.stdlib.human_lib import HumanError, human_bytes, human_duration, human_number


def test_bytes_use_1024_steps():
    assert human_bytes(0) == "0 B"
    assert human_bytes(1023) == "1023 B"
    assert human_bytes(1024) == "1 KB"
    assert human_bytes(1536) == "1.5 KB"
    assert human_bytes(5.97 * (1024 ** 3)) == "5.97 GB"
    try:
        human_bytes(-4)
        raise AssertionError("a negative size must fail")
    except HumanError as exc:
        assert "byte" in str(exc)


def test_durations_split_hours_minutes_and_seconds():
    assert human_duration(134) == "2m 14s"
    assert human_duration(60) == "1m"
    assert human_duration(3661) == "1h 1m 1s"
    assert human_duration(0) == "0s"
    try:
        human_duration(-1)
        raise AssertionError("a negative duration must fail")
    except HumanError as exc:
        assert "duration" in str(exc)


def test_numbers_gain_thousands_separators():
    assert human_number(1234567) == "1,234,567"
    assert human_number(-1200) == "-1,200"
    assert human_number(12.5) == "12.5"
    try:
        human_number("nope")
        raise AssertionError("a non-number must fail")
    except HumanError as exc:
        assert "number" in str(exc)
