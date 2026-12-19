"""Bounded lookback for streaming text stops and token-ID stops."""
from __future__ import annotations

import sys
from collections.abc import Iterable
from pathlib import Path


class TextStopMatcher:
    """Release ordinary text immediately and never emit a matched marker."""

    def __init__(self, stops: Iterable[str]) -> None:
        self._stops = tuple(dict.fromkeys(stops))
        if any(not isinstance(stop, str) or not stop for stop in self._stops):
            raise ValueError("text stops must be nonempty strings")
        self._held = ""
        self.stopped = False

    def feed(self, text: str) -> tuple[str, bool]:
        if self.stopped:
            return "", True
        buffer = self._held + text
        first = min((pos for stop in self._stops if (pos := buffer.find(stop)) >= 0), default=-1)
        if first >= 0:
            self.stopped = True
            self._held = ""
            return buffer[:first], True
        keep = 0
        for stop in self._stops:
            for size in range(min(len(stop) - 1, len(buffer)), keep, -1):
                if buffer.endswith(stop[:size]):
                    keep = size
                    break
        end = len(buffer) - keep
        self._held = buffer[end:]
        return buffer[:end], False

    def flush(self) -> str:
        held, self._held = self._held, ""
        return held


class TokenStopMatcher:
    """Hold only proper stop prefixes and treat EOS as a separate boundary."""

    def __init__(self, stops: Iterable[Iterable[int]], *, eos_ids: Iterable[int] = ()) -> None:
        self._stops = frozenset(tuple(stop) for stop in stops)
        self._eos = frozenset(eos_ids)
        if any(not stop or any(type(token) is not int or token < 0 for token in stop) for stop in self._stops):
            raise ValueError("token stops must be nonempty sequences of nonnegative integer IDs")
        if any(type(token) is not int or token < 0 for token in self._eos):
            raise ValueError("EOS IDs must be nonnegative integers")
        self._prefixes = frozenset(stop[:size] for stop in self._stops for size in range(1, len(stop)))
        self._max_len = max(map(len, self._stops), default=0)
        self._held: tuple[int, ...] = ()
        self.reason: str | None = None

    def feed(self, token: int) -> tuple[int, ...]:
        if self.reason is not None:
            return ()
        if type(token) is not int or token < 0:
            raise ValueError("token ID must be a nonnegative integer")
        if token in self._eos:
            self.reason = "eos"
            return self.flush()
        buffer = self._held + (token,)
        for size in range(min(len(buffer), self._max_len), 0, -1):
            if buffer[-size:] in self._stops:
                self.reason = "stop"
                self._held = ()
                return buffer[:-size]
        for size in range(min(len(buffer), self._max_len - 1), 0, -1):
            if buffer[-size:] in self._prefixes:
                self._held = buffer[-size:]
                return buffer[:-size]
        self._held = ()
        return buffer

    def flush(self) -> tuple[int, ...]:
        held, self._held = self._held, ()
        return held


def main() -> int:
    import unittest

    tests = Path(__file__).resolve().parents[3] / "tests"
    suite = unittest.defaultTestLoader.discover(str(tests), pattern="test_native_stop_matcher.py")
    if suite.countTestCases() == 0 or not unittest.TextTestRunner(verbosity=2).run(suite).wasSuccessful():
        return 1
    print("ATLAS3_094_OK: streaming stop lookback and EOS verified")
    return 0


if __name__ == "__main__":
    sys.exit(main())
