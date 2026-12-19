"""WHISP-094: Core assertions & testing helpers."""

from __future__ import annotations

from typing import Any


class WhisperAssertionError(AssertionError):
    """Raised when a Whisper stdlib assertion fails."""


def assert_eq(actual: Any, expected: Any, message: str = "") -> None:
    if actual != expected:
        prefix = f"{message}: " if message else ""
        raise WhisperAssertionError(f"{prefix}expected {expected!r}, got {actual!r}")


def assert_ne(actual: Any, unexpected: Any, message: str = "") -> None:
    if actual == unexpected:
        prefix = f"{message}: " if message else ""
        raise WhisperAssertionError(f"{prefix}expected value != {unexpected!r}")


def assert_true(condition: Any, message: str = "") -> None:
    if not bool(condition):
        raise WhisperAssertionError(message or f"expected truthy value, got {condition!r}")


def assert_ok(result: Any, message: str = "") -> Any:
    if isinstance(result, dict):
        if result.get("ok") is True:
            return result.get("value")
        raise WhisperAssertionError(f"{message or 'expected Ok'}, got Err({result.get('error')!r})")
    if hasattr(result, "is_ok") and callable(result.is_ok):
        if result.is_ok():
            return getattr(result, "value", result)
        raise WhisperAssertionError(f"{message or 'expected Ok'}, got Err({getattr(result, 'error', result)!r})")
    raise WhisperAssertionError(f"Unsupported Result type: {type(result).__name__}")


def assert_err(result: Any, message: str = "") -> Any:
    if isinstance(result, dict):
        if result.get("ok") is False:
            return result.get("error")
        raise WhisperAssertionError(f"{message or 'expected Err'}, got Ok({result.get('value')!r})")
    if hasattr(result, "is_ok") and callable(result.is_ok):
        if not result.is_ok():
            return getattr(result, "error", result)
        raise WhisperAssertionError(f"{message or 'expected Err'}, got Ok({getattr(result, 'value', result)!r})")
    raise WhisperAssertionError(f"Unsupported Result type: {type(result).__name__}")
