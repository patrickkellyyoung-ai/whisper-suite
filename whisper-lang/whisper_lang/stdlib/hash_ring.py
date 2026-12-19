"""Deterministic SHA-256 consistent hashing with weighted virtual nodes."""
from __future__ import annotations

import sys

if __package__ in (None, ""):
    sys.path.pop(0)
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import hashlib
import threading
from bisect import bisect_left
from collections.abc import Iterable
from pathlib import Path

__all__ = ["HashRing", "HashRingError", "create"]


class HashRingError(ValueError):
    def __init__(self, code: str, message: str):
        self.code = code
        super().__init__(message)


def _positive(value: int, name: str) -> None:
    if type(value) is not int or value < 1:
        raise HashRingError("INVALID_INPUT", f"{name} must be a positive integer")


def _node_bytes(node: str) -> bytes:
    if not isinstance(node, str) or not node.strip():
        raise HashRingError("INVALID_NODE", "node must be a nonblank string")
    try:
        raw = node.encode("utf-8")
    except UnicodeEncodeError as error:
        raise HashRingError("INVALID_NODE", "node must be valid UTF-8") from error
    if len(raw) > 1024:
        raise HashRingError("INVALID_NODE", "node exceeds 1024 UTF-8 bytes")
    return raw


def _key_hash(key: str | bytes) -> int:
    if isinstance(key, str):
        try:
            raw = key.encode("utf-8")
        except UnicodeEncodeError as error:
            raise HashRingError("INVALID_KEY", "key must be valid UTF-8") from error
    elif isinstance(key, bytes):
        raw = key
    else:
        raise HashRingError("INVALID_KEY", "key must be str or bytes")
    digest = hashlib.sha256(b"key\0")
    digest.update(raw)
    return int.from_bytes(digest.digest(), "big")


class HashRing:
    """Exact node names, stable across insertion order, processes and hash seeds.

    A node gets replicas * weight virtual points. Adding/removing a node never
    changes another node's points; only affected clockwise key intervals move.
    get_nodes requires the requested number of distinct physical nodes, rather
    than silently returning fewer replicas. Operations use one consistent lock.
    snapshot stores topology, not keys/data; restoration regenerates all points.
    """

    def __init__(self, nodes: Iterable[str] = (), *, replicas: int = 128,
                 max_points: int = 1_000_000):
        _positive(replicas, "replicas")
        _positive(max_points, "max_points")
        if replicas > max_points:
            raise HashRingError("CAPACITY", "replicas exceeds max_points")
        if isinstance(nodes, (str, bytes)):
            raise HashRingError("INVALID_INPUT", "nodes must be an iterable of node names")
        self._replicas, self._max_points = replicas, max_points
        self._weights: dict[str, int] = {}
        self._points: list[tuple[int, str, int]] = []
        self._positions: list[int] = []
        self._lock = threading.RLock()
        for node in nodes:
            self.add(node)

    @property
    def replicas(self) -> int:
        return self._replicas

    @property
    def max_points(self) -> int:
        return self._max_points

    def add(self, node: str, *, weight: int = 1) -> bool:
        encoded = _node_bytes(node)
        _positive(weight, "weight")
        with self._lock:
            if node in self._weights:
                if self._weights[node] != weight:
                    raise HashRingError("NODE_EXISTS", "remove the node before changing its weight")
                return False
            count = self._replicas * weight
            if count + len(self._points) > self._max_points:
                raise HashRingError("CAPACITY", "virtual point capacity exceeded")
            points = [(int.from_bytes(hashlib.sha256(
                b"vnode\0" + encoded + b"\0" + index.to_bytes(8, "big")).digest(), "big"), node, index)
                for index in range(count)]
            updated = sorted(self._points + points)
            self._points = updated
            self._positions = [point[0] for point in updated]
            self._weights[node] = weight
            return True

    def remove(self, node: str) -> None:
        _node_bytes(node)
        with self._lock:
            if node not in self._weights:
                raise HashRingError("UNKNOWN_NODE", "cannot remove a node outside the ring")
            updated = [point for point in self._points if point[1] != node]
            self._points = updated
            self._positions = [point[0] for point in updated]
            del self._weights[node]

    def nodes(self) -> list[str]:
        with self._lock:
            return sorted(self._weights)

    def get_node(self, key: str | bytes) -> str:
        return self.get_nodes(key, count=1)[0]

    def get_nodes(self, key: str | bytes, *, count: int = 1) -> list[str]:
        _positive(count, "count")
        position = _key_hash(key)
        with self._lock:
            if not self._points:
                raise HashRingError("EMPTY_RING", "cannot route a key on an empty ring")
            if count > len(self._weights):
                raise HashRingError("INSUFFICIENT_NODES", "not enough distinct physical nodes")
            start = bisect_left(self._positions, position) % len(self._points)
            selected: list[str] = []
            seen: set[str] = set()
            for offset in range(len(self._points)):
                node = self._points[(start + offset) % len(self._points)][1]
                if node not in seen:
                    selected.append(node)
                    seen.add(node)
                    if len(selected) == count:
                        return selected
            raise HashRingError("CORRUPT_RING", "virtual points do not represent the physical nodes")

    lookup = get_node

    def snapshot(self) -> dict:
        with self._lock:
            return {"replicas": self._replicas, "max_points": self._max_points,
                    "nodes": {node: self._weights[node] for node in sorted(self._weights)}}

    @classmethod
    def from_snapshot(cls, snapshot: dict) -> HashRing:
        if (not isinstance(snapshot, dict) or set(snapshot) != {"replicas", "max_points", "nodes"}
                or not isinstance(snapshot["nodes"], dict)):
            raise HashRingError("INVALID_INPUT", "invalid ring topology snapshot")
        ring = cls(replicas=snapshot["replicas"], max_points=snapshot["max_points"])
        for node, weight in snapshot["nodes"].items():
            ring.add(node, weight=weight)
        return ring


def create(nodes: Iterable[str] = (), *, replicas: int = 128,
           max_points: int = 1_000_000) -> HashRing:
    return HashRing(nodes, replicas=replicas, max_points=max_points)


def main() -> int:
    import pytest

    root = Path(__file__).resolve().parents[2]
    result = pytest.main([str(root / "tests" / "v03" / "test_whisp_460_hash_ring.py"), "-q"])
    if result == 0:
        print("WHISP_460_OK")
    return result


if __name__ == "__main__":
    raise SystemExit(main())
