"""Unicode code-point trie for exact dictionary lookup and sorted autocomplete.

Keys are case-sensitive and not implicitly normalized. Empty keys are valid.
Payloads may be any Python/Whisper value, including None. Mutations are not
thread-safe; callers needing concurrent access must synchronize externally.
"""
from __future__ import annotations

import sys

if __package__ in (None, ""):
    sys.path.pop(0)
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path

from whisper_lang.vm.values import Int, Str

__all__ = ["Trie"]
_MISSING = object()


@dataclass
class _Node:
    children: dict[str, _Node] = field(default_factory=dict)
    terminal: bool = False
    value: object = None
    count: int = 0


def _text(value):
    if isinstance(value, Str):
        return value.text
    if not isinstance(value, str):
        raise TypeError("trie key/prefix must be str or Str")
    return value


def _limit(value):
    if isinstance(value, Int):
        value = value.n
    if value is not None and (isinstance(value, bool) or not isinstance(value, int) or value < 0):
        raise ValueError("limit must be a nonnegative integer or None")
    return value


class Trie:
    def __init__(self, entries=()):
        self._root = _Node()
        if isinstance(entries, Mapping):
            for key, value in entries.items():
                self.insert(key, value)
        else:
            if isinstance(entries, (str, Str, bytes)):
                raise TypeError("entries must be a mapping or iterable of words")
            for key in entries:
                self.insert(key)

    def __len__(self):
        return self._root.count

    def _find(self, key):
        node = self._root
        for char in key:
            node = node.children.get(char)
            if node is None:
                return None
        return node

    def insert(self, key, value=None):
        """Upsert payload; return True only when this creates a new key."""
        key = _text(key)
        node = self._root
        path = [node]
        for char in key:
            if char not in node.children:
                node.children[char] = _Node()
            node = node.children[char]
            path.append(node)
        fresh = not node.terminal
        node.terminal, node.value = True, value
        if fresh:
            for ancestor in path:
                ancestor.count += 1
        return fresh

    def contains(self, key):
        node = self._find(_text(key))
        return node is not None and node.terminal

    def get(self, key, default=_MISSING):
        key = _text(key)
        node = self._find(key)
        if node is not None and node.terminal:
            return node.value
        if default is not _MISSING:
            return default
        raise KeyError(key)

    def remove(self, key):
        """Remove exactly one key; retain descendants and prune dead branches."""
        key = _text(key)
        node = self._root
        path, edges = [node], []
        for char in key:
            child = node.children.get(char)
            if child is None:
                return False
            edges.append((node, char))
            node = child
            path.append(node)
        if not node.terminal:
            return False
        node.terminal, node.value = False, None
        for ancestor in path:
            ancestor.count -= 1
        for parent, char in reversed(edges):
            if parent.children[char].count:
                break
            del parent.children[char]
        return True

    def prefix_count(self, prefix=""):
        node = self._find(_text(prefix))
        return 0 if node is None else node.count

    def items(self, prefix="", limit=None):
        prefix, limit = _text(prefix), _limit(limit)
        node = self._find(prefix)
        if node is None or limit == 0:
            return []
        out, stack = [], [(node, prefix)]
        while stack:
            current, word = stack.pop()
            if current.terminal:
                out.append((word, current.value))
                if limit is not None and len(out) == limit:
                    break
            for char in sorted(current.children, reverse=True):
                stack.append((current.children[char], word + char))
        return out

    def autocomplete(self, prefix="", limit=10):
        return [word for word, _ in self.items(prefix, limit)]

    def longest_prefix(self, text):
        """Longest stored key that prefixes text, as (key,payload), or None."""
        text = _text(text)
        node = self._root
        best = (0, node.value) if node.terminal else None
        for length, char in enumerate(text, 1):
            node = node.children.get(char)
            if node is None:
                break
            if node.terminal:
                best = (length, node.value)
        return None if best is None else (text[:best[0]], best[1])


EXPORTS = {"Trie": Trie}


def main():
    import pytest
    root = Path(__file__).resolve().parents[2]
    result = pytest.main([str(root / "tests" / "v03" / "test_whisp_457_trie.py"), "-q"])
    if result == 0:
        print("WHISP457_TRIE_OK")
    return int(result)


if __name__ == "__main__":
    raise SystemExit(main())
