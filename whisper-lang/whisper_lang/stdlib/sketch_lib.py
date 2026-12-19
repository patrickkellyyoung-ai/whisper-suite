"""WHISP-443: std.bloom / std.sketch - Bloom filter & HyperLogLog.

Probabilistic sketches with deterministic hashing (SHA-256 based
double hashing for the bloom filter, 64-bit hash rank statistics for
HyperLogLog) - same items always map to the same bits/registers on
every machine and run:

>>> bloom = BloomFilter(capacity=1000, false_positive=0.01)
... bloom.add("user:42"); "user:42" in bloom
True
>>> hll = HyperLogLog(p=12)
... [hll.add(i) for i in range(10_000)]
... hll.estimate()          # within a few percent of 10000
9923.4...

Bloom sizing uses the optimal m = -n ln(p) / (ln 2)^2 bits and
k = (m/n) ln 2 hashes.  Membership has no false negatives; the false
positive rate follows (1 - e^(-kn/m))^k.  HyperLogLog uses the
standard alpha_m estimator with small-range (linear counting) and
large-range corrections, and merges by register-wise max.
"""
from __future__ import annotations

import base64
import hashlib
import json
import math
from pathlib import Path
from typing import Union

__all__ = ["BloomFilter", "HyperLogLog"]


def _item_bytes(item) -> bytes:
    if isinstance(item, bytes):
        return item
    if isinstance(item, str):
        return item.encode("utf-8")
    return json.dumps(item, sort_keys=True, default=str).encode("utf-8")


def _hash64(data: bytes) -> int:
    return int.from_bytes(hashlib.sha256(data).digest()[:8], "little")


# --------------------------------------------------------------------------
# Bloom filter
# --------------------------------------------------------------------------
class BloomFilter:
    """Counting-free bloom filter with optimal sizing for a target FPR."""

    def __init__(self, capacity: int = 1000, false_positive: float = 0.01,
                 m: int = None, k: int = None, _bits: bytearray = None):
        if capacity < 1:
            raise ValueError(f"capacity must be >= 1, got {capacity}")
        if not 0.0 < false_positive < 1.0:
            raise ValueError(f"false_positive must be in (0, 1), got {false_positive}")
        self.capacity = capacity
        self.false_positive = float(false_positive)
        if m is None or k is None:
            ln2 = math.log(2)
            ideal_m = math.ceil(-capacity * math.log(false_positive) / (ln2 * ln2))
            ideal_k = max(1, round((ideal_m / capacity) * ln2))
            self.m = ideal_m if m is None else m
            self.k = ideal_k if k is None else k
        else:
            self.m, self.k = m, k
        if self.m < 1 or self.k < 1:
            raise ValueError("m and k must be >= 1")
        self._bits = _bits if _bits is not None else bytearray((self.m + 7) // 8)
        self._added = 0

    def _positions(self, item) -> list:
        digest = hashlib.sha256(_item_bytes(item)).digest()
        h1 = int.from_bytes(digest[:8], "little")
        h2 = int.from_bytes(digest[8:16], "little") or 1
        return [(h1 + i * h2) % self.m for i in range(self.k)]

    def add(self, item) -> None:
        for pos in self._positions(item):
            self._bits[pos >> 3] |= 1 << (pos & 7)
        self._added += 1

    def __contains__(self, item) -> bool:
        return all(self._bits[p >> 3] >> (p & 7) & 1 for p in self._positions(item))

    def __len__(self) -> int:
        return self._added

    def bits_set(self) -> int:
        return sum(bin(b).count("1") for b in self._bits)

    def estimated_count(self) -> float:
        """Distinct items estimate from the fill fraction."""
        x = self.bits_set()
        if x == 0:
            return 0.0
        if x >= self.m:
            return float("inf")
        return -self.m / self.k * math.log(1.0 - x / self.m)

    def expected_fpr(self, n_items: float = None) -> float:
        n = self._added if n_items is None else n_items
        return (1.0 - math.exp(-self.k * n / self.m)) ** self.k

    def to_dict(self) -> dict:
        return {"m": self.m, "k": self.k, "capacity": self.capacity,
                "false_positive": self.false_positive,
                "added": self._added,
                "bits": base64.b64encode(bytes(self._bits)).decode("ascii")}

    @classmethod
    def from_dict(cls, d: dict) -> "BloomFilter":
        f = cls(capacity=int(d.get("capacity", 1000)),
                false_positive=float(d.get("false_positive", 0.01)),
                m=int(d["m"]), k=int(d["k"]),
                _bits=bytearray(base64.b64decode(d["bits"])))
        f._added = int(d.get("added", 0))
        return f

    def save(self, path: Union[str, Path]) -> str:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(self.to_dict()), encoding="utf-8")
        return str(p)

    @classmethod
    def load(cls, path: Union[str, Path]) -> "BloomFilter":
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))

    def __repr__(self):
        return (f"BloomFilter(m={self.m}, k={self.k}, capacity={self.capacity}, "
                f"added={self._added})")


# --------------------------------------------------------------------------
# HyperLogLog
# --------------------------------------------------------------------------
def _alpha(m: int) -> float:
    if m == 16:
        return 0.673
    if m == 32:
        return 0.697
    if m == 64:
        return 0.709
    return 0.7213 / (1.0 + 1.079 / m)


class HyperLogLog:
    """HyperLogLog cardinality estimator over 64-bit hashes."""

    def __init__(self, p: int = 12, _registers: bytearray = None):
        if not 4 <= p <= 18:
            raise ValueError(f"precision p must be in [4, 18], got {p}")
        self.p = p
        self.m = 1 << p
        self._registers = (_registers if _registers is not None
                           else bytearray(self.m))
        self._added = 0

    def add(self, item) -> None:
        h = _hash64(_item_bytes(item))
        idx = h >> (64 - self.p)
        w = h & ((1 << (64 - self.p)) - 1)
        width = 64 - self.p
        # rho: 1 + leading zeros of w within `width` bits (width+1 if w == 0)
        rho = width - w.bit_length() + 1 if w else width + 1
        if rho > self._registers[idx]:
            self._registers[idx] = rho
        self._added += 1

    def duplicates_ignored(self) -> int:
        return self._added

    def estimate(self) -> float:
        m = self.m
        indicator = sum(2.0 ** -r for r in self._registers)
        est = _alpha(m) * m * m / indicator
        zeros = self._registers.count(0)
        if est <= 2.5 * m and zeros:
            est = m * math.log(m / zeros)
        elif est > (1.0 / 30.0) * float(1 << 64):
            est = -float(1 << 64) * math.log(1.0 - est / float(1 << 64))
        return float(est)

    def count(self) -> float:
        return self.estimate()

    def merge(self, other: "HyperLogLog") -> "HyperLogLog":
        if not isinstance(other, HyperLogLog) or other.p != self.p:
            raise ValueError("can only merge HyperLogLog instances with equal precision p")
        merged = HyperLogLog(self.p)
        merged._registers = bytearray(max(a, b) for a, b in
                                      zip(self._registers, other._registers))
        merged._added = self._added + other._added
        return merged

    def to_dict(self) -> dict:
        return {"p": self.p, "added": self._added,
                "registers": base64.b64encode(bytes(self._registers)).decode("ascii")}

    @classmethod
    def from_dict(cls, d: dict) -> "HyperLogLog":
        h = cls(p=int(d["p"]),
                _registers=bytearray(base64.b64decode(d["registers"])))
        h._added = int(d.get("added", 0))
        return h

    def save(self, path: Union[str, Path]) -> str:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(self.to_dict()), encoding="utf-8")
        return str(p)

    @classmethod
    def load(cls, path: Union[str, Path]) -> "HyperLogLog":
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))

    def __repr__(self):
        return f"HyperLogLog(p={self.p}, added={self._added}, estimate={self.estimate():.1f})"
