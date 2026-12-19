"""Longest-match trie for indivisible special and control tokens."""
from __future__ import annotations

import sys
from collections.abc import Iterator, Mapping
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class _Node:
    children: dict[str, _Node] = field(default_factory=dict)
    token_id: int | None = None


class SpecialTokenTrie:
    """Split literal text at the leftmost, longest known special token."""

    def __init__(self, tokens: Mapping[str, int]) -> None:
        self._root = _Node()
        for token, token_id in tokens.items():
            if not isinstance(token, str) or not token:
                raise ValueError("special-token spelling must be a non-empty string")
            if type(token_id) is not int or token_id < 0:
                raise ValueError(f"invalid special-token id for {token!r}: {token_id!r}")
            node = self._root
            for char in token:
                child = node.children.get(char)
                if child is None:
                    child = node.children[char] = _Node()
                node = child
            node.token_id = token_id

    def _longest(self, text: str, offset: int) -> tuple[int, int | None]:
        node = self._root
        end = offset
        token_id = None
        for index in range(offset, len(text)):
            child = node.children.get(text[index])
            if child is None:
                break
            node = child
            if node.token_id is not None:
                end, token_id = index + 1, node.token_id
        return end, token_id

    def split(self, text: str) -> Iterator[tuple[str, int | None]]:
        """Yield nonempty spans; an absent ID marks ordinary text."""
        if not isinstance(text, str):
            raise TypeError("text must be a string")
        if not self._root.children:
            if text:
                yield text, None
            return
        offset = plain = 0
        while offset < len(text):
            end, token_id = self._longest(text, offset)
            if token_id is None:
                offset += 1
                continue
            if plain < offset:
                yield text[plain:offset], None
            yield text[offset:end], token_id
            offset = plain = end
        if plain < len(text):
            yield text[plain:], None


def main() -> int:
    import unittest

    tests = Path(__file__).resolve().parents[3] / "tests"
    suite = unittest.defaultTestLoader.discover(str(tests), pattern="test_native_special_tokens.py")
    if suite.countTestCases() == 0 or not unittest.TextTestRunner(verbosity=2).run(suite).wasSuccessful():
        return 1
    print("ATLAS3_083_OK: longest-match control tokens and GGUF BPE round-trip verified")
    return 0


if __name__ == "__main__":
    sys.exit(main())
