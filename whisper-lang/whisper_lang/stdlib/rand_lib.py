"""WHISP-310: std.rand — seeded PRNG, shuffle, choice & UUIDv4/v7.

A deterministic SplitMix64-backed :class:`Rand` (same seed, same
sequence, on every host) with unbiased range generation via rejection
sampling, plus CSPRNG helpers (``token_bytes``/``token_hex``/
``token_urlsafe`` from ``secrets``) for security-sensitive values, and
sortable ``uuid7`` generation: 48-bit millisecond timestamp first, so
lexicographic order matches creation order, with a monotonic counter
guaranteeing strictly increasing ids even within one millisecond or
when the clock moves backwards.
"""
from __future__ import annotations

import secrets
import time
import uuid as _uuid
from dataclasses import dataclass

_MASK64 = (1 << 64) - 1
_GAMMA = 0x9E3779B97F4A7C15


class RandError(ValueError):
    pass


class Rand:
    """SplitMix64 PRNG: fast, deterministic, 64-bit state."""

    def __init__(self, seed: int | None = None):
        if seed is None:
            seed = secrets.randbits(64)
        if not isinstance(seed, int):
            raise RandError(f"seed must be an int, got {type(seed).__name__}")
        self._state = seed & _MASK64
        self._uuid7_last_ms = -1
        self._uuid7_counter = 0

    # -- core -----------------------------------------------------------------
    def next_uint64(self) -> int:
        self._state = (self._state + _GAMMA) & _MASK64
        z = self._state
        z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & _MASK64
        z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & _MASK64
        return z ^ (z >> 31)

    def getrandbits(self, k: int) -> int:
        if k < 0:
            raise RandError("getrandbits width must be >= 0")
        value = 0
        while k > 0:
            take = min(k, 64)
            value = (value << take) | (self.next_uint64() >> (64 - take))
            k -= take
        return value

    def randrange(self, n: int) -> int:
        """Unbiased integer in [0, n) via rejection sampling."""
        if n <= 0:
            raise RandError(f"randrange bound must be positive, got {n}")
        width = max(1, (n - 1).bit_length())
        while True:
            value = self.getrandbits(width)
            if value < n:
                return value

    def randint(self, lo: int, hi: int) -> int:
        """Integer in [lo, hi] inclusive."""
        if hi < lo:
            raise RandError(f"randint requires lo <= hi, got {lo} > {hi}")
        return lo + self.randrange(hi - lo + 1)

    def random(self) -> float:
        """Float in [0.0, 1.0)."""
        return (self.next_uint64() >> 11) / float(1 << 53)

    def uniform(self, lo: float, hi: float) -> float:
        return lo + (hi - lo) * self.random()

    # -- sequences --------------------------------------------------------------
    def choice(self, seq):
        if len(seq) == 0:
            raise RandError("choice from empty sequence")
        return seq[self.randrange(len(seq))]

    def choices(self, seq, k: int = 1) -> list:
        if k < 0:
            raise RandError("choices count must be >= 0")
        return [self.choice(seq) for _ in range(k)]

    def shuffle(self, seq: list) -> list:
        """In-place Fisher-Yates shuffle; returns the same list."""
        for i in range(len(seq) - 1, 0, -1):
            j = self.randrange(i + 1)
            seq[i], seq[j] = seq[j], seq[i]
        return seq

    def sample(self, seq, k: int) -> list:
        """k distinct elements without replacement."""
        if k < 0 or k > len(seq):
            raise RandError(f"sample size {k} out of range for sequence of {len(seq)}")
        pool = list(seq)
        self.shuffle(pool)
        return pool[:k]

    def randbytes(self, n: int) -> bytes:
        if n < 0:
            raise RandError("byte count must be >= 0")
        return self.getrandbits(8 * n).to_bytes(n, "big") if n else b""

    # -- UUIDs -------------------------------------------------------------------
    def uuid4(self) -> str:
        b = bytearray(self.randbytes(16))
        b[6] = (b[6] & 0x0F) | 0x40
        b[8] = (b[8] & 0x3F) | 0x80
        return str(_uuid.UUID(bytes=bytes(b)))

    def uuid7(self, now_ms: int | None = None) -> str:
        """Sortable UUIDv7; strictly monotonic per generator instance."""
        ms = int(time.time() * 1000) if now_ms is None else int(now_ms)
        if ms < 0 or ms >= 1 << 48:
            raise RandError(f"uuid7 timestamp out of 48-bit range: {ms}")
        if ms > self._uuid7_last_ms:
            self._uuid7_last_ms = ms
            self._uuid7_counter = self.getrandbits(12)
        else:
            ms = self._uuid7_last_ms
            self._uuid7_counter += 1
            if self._uuid7_counter > 0xFFF:  # counter overflow: bump the clock
                ms += 1
                if ms >= 1 << 48:
                    raise RandError("uuid7 timestamp overflow")
                self._uuid7_last_ms = ms
                self._uuid7_counter = self.getrandbits(12)
        rand_b = self.getrandbits(62)
        value = (ms << 80) | (0x7 << 76) | (self._uuid7_counter << 64) \
            | (0b10 << 62) | rand_b
        return str(_uuid.UUID(int=value))


# -- CSPRNG tokens (never from the seeded PRNG) -----------------------------------

def token_bytes(n: int) -> bytes:
    return secrets.token_bytes(n)


def token_hex(nbytes: int) -> str:
    return secrets.token_hex(nbytes)


def token_urlsafe(nbytes: int) -> str:
    return secrets.token_urlsafe(nbytes)


def uuid4() -> str:
    return str(_uuid.uuid4())


def uuid7(now_ms: int | None = None) -> str:
    return _DEFAULT.uuid7(now_ms)


_DEFAULT = Rand()
