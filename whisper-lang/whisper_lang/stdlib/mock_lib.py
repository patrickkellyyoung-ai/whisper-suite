"""Test helpers for Python-backed .wh tests, using standard-library mock tools.

TempDir is a scoped fixture, not a process or hostile-code sandbox.
Recorded argument values retain references, matching unittest.mock semantics.
"""
from __future__ import annotations

import sys

if __package__ in (None, ""):
    sys.path.pop(0)

import tempfile
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Any, Callable, Mapping
from unittest.mock import Mock, patch as _patch

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))


@dataclass(frozen=True)
class Call:
    args: tuple[Any, ...]
    kwargs: Mapping[str, Any]


class Spy:
    """Call the original function, recording arguments even when it raises."""

    def __init__(self, function: Callable):
        if not callable(function):
            raise TypeError("spy requires a callable")
        self._mock = Mock(wraps=function)

    def __call__(self, *args, **kwargs):
        return self._mock(*args, **kwargs)

    @property
    def call_count(self) -> int:
        return self._mock.call_count

    @property
    def calls(self) -> tuple[Call, ...]:
        return tuple(Call(record.args, MappingProxyType(dict(record.kwargs)))
                     for record in self._mock.call_args_list)

    def assert_called_once_with(self, *args, **kwargs) -> None:
        self._mock.assert_called_once_with(*args, **kwargs)

    def assert_not_called(self) -> None:
        self._mock.assert_not_called()

    def reset(self) -> None:
        self._mock.reset_mock()


def spy(function: Callable) -> Spy:
    return Spy(function)


def stub(value: Any = None, *, effect=None) -> Mock:
    """Create a recording test double with explicit value or mock side_effect."""
    return Mock(return_value=value, side_effect=effect)


def patch(target: object, attribute: str, replacement: Any):
    """Temporarily replace an existing attribute and restore it on every exit."""
    if not isinstance(attribute, str) or not attribute:
        raise ValueError("patch attribute must be a non-empty string")
    return _patch.object(target, attribute, replacement, create=False)


class TempDir:
    """Owned temporary fixture with guarded relative file creation and cleanup."""

    def __init__(self, parent: str | Path | None = None):
        self._temporary = tempfile.TemporaryDirectory(prefix="whisper-test-", dir=parent)
        self.path = Path(self._temporary.name).resolve()
        self._closed = False

    def file(self, relative: str, content: str | bytes = "") -> Path:
        if self._closed:
            raise RuntimeError("Temporary fixture is closed")
        if not isinstance(relative, str) or not relative or "\0" in relative:
            raise ValueError("Fixture filename must be a non-empty relative path")
        name = Path(relative)
        if name.is_absolute() or name.drive or ".." in name.parts:
            raise ValueError("Fixture paths must remain inside their temporary directory")
        destination = (self.path / name).resolve()
        if not destination.is_relative_to(self.path) or destination == self.path:
            raise ValueError("Fixture path escapes its temporary directory")
        if not isinstance(content, (str, bytes)):
            raise TypeError("Fixture contents must be text or bytes")
        destination.parent.mkdir(parents=True, exist_ok=True)
        if isinstance(content, bytes):
            destination.write_bytes(content)
        else:
            destination.write_text(content, encoding="utf-8")
        return destination

    def close(self) -> None:
        if not self._closed:
            self._temporary.cleanup()
            self._closed = True

    def __enter__(self):
        if self._closed:
            raise RuntimeError("Temporary fixture is closed")
        return self

    def __exit__(self, *_):
        self.close()


EXPORTS = {"Call": Call, "Spy": Spy, "spy": spy, "stub": stub, "patch": patch, "TempDir": TempDir}


def main() -> int:
    import pytest

    result = pytest.main([str(Path(__file__).resolve().parents[2] / "tests" / "v02" /
                              "test_whisp_329_mock.py"), "-q", "-s"])
    if result == 0:
        print("WHISP-329 PASS: actual callable spies, patch restoration and temporary fixture cleanup")
    return int(result)


if __name__ == "__main__":
    raise SystemExit(main())
