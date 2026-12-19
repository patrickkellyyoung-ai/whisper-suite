"""Whisper stdlib: crypto hashing & UUID utilities (WHISP-096).

``sha256``, ``blake2b``, ``hmac`` and ``uuid4`` for Whisper programs, with no IDE or third-party dependency.

Two interchangeable implementations of each hash:

* the **reference** implementations here (``Sha256``, ``Blake2b``) follow FIPS 180-4 and RFC 7693 literally - the SHA-256
  round constants and initial state are *derived* from the primes (integer cube/square roots), not typed in - so the
  runtime never depends on a system crypto library being present or correct;
* the **native** fast path (``hashlib``), used by default by the module-level helpers.

The test-suite proves the two agree on NIST/RFC vectors and on thousands of randomized inputs that straddle every block
boundary.  ``hmac`` is RFC 2104 written over whichever hash is chosen; ``uuid4`` is RFC 4122 version 4 from the OS CSPRNG.

Inputs are ``bytes``-like or ``str`` (encoded as UTF-8 - the Whisper string encoding).  Every misuse raises
``CryptoError`` with a stable ``code``.
"""
from __future__ import annotations

import hashlib
import hmac as _py_hmac
import os
import re
import struct
from typing import Callable, Optional, Union

__all__ = ["CryptoError", "Sha256", "Blake2b", "sha256", "sha256_hex", "blake2b", "blake2b_hex", "hmac", "hmac_hex",
           "compare_digest", "uuid4", "uuid4_bytes", "uuid_parse", "uuid_version", "uuid_is_valid", "hex_encode",
           "hex_decode", "SHA256_BLOCK", "BLAKE2B_BLOCK"]

Data = Union[bytes, bytearray, memoryview, str]
SHA256_BLOCK = 64
BLAKE2B_BLOCK = 128


class CryptoError(ValueError):
    """Misuse of a crypto helper. ``code`` is stable: BAD_TYPE, BAD_PARAM, BAD_HEX, BAD_UUID, UNKNOWN_ALGORITHM."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(f"{code}: {message}")
        self.code, self.detail = code, message


def _b(data: Data, what: str = "data") -> bytes:
    if isinstance(data, str):
        return data.encode("utf-8")
    if isinstance(data, (bytes, bytearray, memoryview)):
        return bytes(data)
    raise CryptoError("BAD_TYPE", f"{what} must be bytes or str, got {type(data).__name__}")


# ====================================================================== SHA-256 (FIPS 180-4)
def _primes(n: int) -> list:
    out, c = [], 2
    while len(out) < n:
        if all(c % p for p in out if p * p <= c):
            out.append(c)
        c += 1
    return out


def _iroot(x: int, k: int) -> int:
    """Floor of the k-th root of x using integer arithmetic only."""
    lo, hi = 0, 1 << ((x.bit_length() // k) + 1)
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if mid ** k <= x:
            lo = mid
        else:
            hi = mid - 1
    return lo


_P64 = _primes(64)
# K[i] = first 32 bits of the fractional part of cbrt(prime_i); H0[i] likewise for sqrt of the first 8 primes.
_K = tuple(_iroot(p << 96, 3) & 0xFFFFFFFF for p in _P64)
_H0 = tuple(_iroot(p << 64, 2) & 0xFFFFFFFF for p in _P64[:8])
_M32 = 0xFFFFFFFF


def _rotr(x: int, n: int) -> int:
    return ((x >> n) | (x << (32 - n))) & _M32


class Sha256:
    """Incremental SHA-256: ``update`` / ``digest`` / ``hexdigest`` / ``copy`` (digest() does not consume the state)."""

    name = "sha256"
    digest_size = 32
    block_size = SHA256_BLOCK

    def __init__(self, data: Data = b"") -> None:
        self._h = list(_H0)
        self._buf = b""
        self._len = 0
        first = _b(data)              # validate even when falsy: None must not silently mean "empty"
        if first:
            self.update(first)

    def update(self, data: Data) -> "Sha256":
        d = _b(data)
        self._len += len(d)
        buf = self._buf + d
        n = len(buf) - len(buf) % 64
        for i in range(0, n, 64):
            self._compress(buf[i:i + 64])
        self._buf = buf[n:]
        return self

    def _compress(self, block: bytes) -> None:
        w = list(struct.unpack(">16I", block)) + [0] * 48
        for t in range(16, 64):
            s0 = _rotr(w[t - 15], 7) ^ _rotr(w[t - 15], 18) ^ (w[t - 15] >> 3)
            s1 = _rotr(w[t - 2], 17) ^ _rotr(w[t - 2], 19) ^ (w[t - 2] >> 10)
            w[t] = (w[t - 16] + s0 + w[t - 7] + s1) & _M32
        a, b, c, d, e, f, g, h = self._h
        for t in range(64):
            s1 = _rotr(e, 6) ^ _rotr(e, 11) ^ _rotr(e, 25)
            ch = (e & f) ^ (~e & _M32 & g)
            t1 = (h + s1 + ch + _K[t] + w[t]) & _M32
            s0 = _rotr(a, 2) ^ _rotr(a, 13) ^ _rotr(a, 22)
            maj = (a & b) ^ (a & c) ^ (b & c)
            t2 = (s0 + maj) & _M32
            h, g, f, e, d, c, b, a = g, f, e, (d + t1) & _M32, c, b, a, (t1 + t2) & _M32
        self._h = [(x + y) & _M32 for x, y in zip(self._h, (a, b, c, d, e, f, g, h))]

    def digest(self) -> bytes:
        clone = self.copy()
        pad = b"\x80" + b"\x00" * ((55 - self._len) % 64) + struct.pack(">Q", self._len * 8)
        clone.update(pad)
        clone._len -= len(pad)            # padding is not message length (only matters for introspection)
        return struct.pack(">8I", *clone._h)

    def hexdigest(self) -> str:
        return self.digest().hex()

    def copy(self) -> "Sha256":
        c = Sha256.__new__(Sha256)
        c._h, c._buf, c._len = list(self._h), self._buf, self._len
        return c


# ====================================================================== BLAKE2b (RFC 7693)
_B_IV = (0x6A09E667F3BCC908, 0xBB67AE8584CAA73B, 0x3C6EF372FE94F82B, 0xA54FF53A5F1D36F1,
         0x510E527FADE682D1, 0x9B05688C2B3E6C1F, 0x1F83D9ABFB41BD6B, 0x5BE0CD19137E2179)
_SIGMA = ((0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15), (14, 10, 4, 8, 9, 15, 13, 6, 1, 12, 0, 2, 11, 7, 5, 3),
          (11, 8, 12, 0, 5, 2, 15, 13, 10, 14, 3, 6, 7, 1, 9, 4), (7, 9, 3, 1, 13, 12, 11, 14, 2, 6, 5, 10, 4, 0, 15, 8),
          (9, 0, 5, 7, 2, 4, 10, 15, 14, 1, 11, 12, 6, 8, 3, 13), (2, 12, 6, 10, 0, 11, 8, 3, 4, 13, 7, 5, 15, 14, 1, 9),
          (12, 5, 1, 15, 14, 13, 4, 10, 0, 7, 6, 3, 9, 2, 8, 11), (13, 11, 7, 14, 12, 1, 3, 9, 5, 0, 15, 4, 8, 6, 2, 10),
          (6, 15, 14, 9, 11, 3, 0, 8, 12, 2, 13, 7, 1, 4, 10, 5), (10, 2, 8, 4, 7, 6, 1, 5, 15, 11, 9, 14, 3, 12, 13, 0))
_M64 = 0xFFFFFFFFFFFFFFFF


def _rotr64(x: int, n: int) -> int:
    return ((x >> n) | (x << (64 - n))) & _M64


class Blake2b:
    """Incremental BLAKE2b with keyed mode, salt and personalization (sequential mode, digest 1..64 bytes)."""

    name = "blake2b"
    block_size = BLAKE2B_BLOCK

    def __init__(self, data: Data = b"", *, digest_size: int = 64, key: Data = b"", salt: Data = b"",
                 person: Data = b"") -> None:
        key_b, salt_b, person_b = _b(key, "key"), _b(salt, "salt"), _b(person, "person")
        if isinstance(digest_size, bool) or not isinstance(digest_size, int) or not 1 <= digest_size <= 64:
            raise CryptoError("BAD_PARAM", f"digest_size must be 1..64, got {digest_size!r}")
        if len(key_b) > 64:
            raise CryptoError("BAD_PARAM", f"key longer than 64 bytes ({len(key_b)})")
        if len(salt_b) > 16 or len(person_b) > 16:
            raise CryptoError("BAD_PARAM", "salt and person are at most 16 bytes")
        self.digest_size = digest_size
        h = list(_B_IV)
        h[0] ^= 0x01010000 ^ (len(key_b) << 8) ^ digest_size
        salt_b, person_b = salt_b.ljust(16, b"\x00"), person_b.ljust(16, b"\x00")
        s0, s1 = struct.unpack("<2Q", salt_b)
        p0, p1 = struct.unpack("<2Q", person_b)
        h[4] ^= s0; h[5] ^= s1; h[6] ^= p0; h[7] ^= p1
        self._h, self._t, self._buf = h, 0, b""
        if key_b:
            self._buf = key_b.ljust(BLAKE2B_BLOCK, b"\x00")     # key block is the first (padded) data block
        first = _b(data)
        if first:
            self.update(first)

    def update(self, data: Data) -> "Blake2b":
        self._buf += _b(data)
        # keep at least one (possibly full) block buffered: the LAST block must be compressed with the final flag
        while len(self._buf) > BLAKE2B_BLOCK:
            self._t += BLAKE2B_BLOCK
            self._compress(self._buf[:BLAKE2B_BLOCK], final=False)
            self._buf = self._buf[BLAKE2B_BLOCK:]
        return self

    def _compress(self, block: bytes, final: bool, h: Optional[list] = None, t: Optional[int] = None) -> list:
        h = self._h if h is None else h
        t = self._t if t is None else t
        m = struct.unpack("<16Q", block.ljust(BLAKE2B_BLOCK, b"\x00"))
        v = list(h) + list(_B_IV)
        v[12] ^= t & _M64
        v[13] ^= (t >> 64) & _M64
        if final:
            v[14] ^= _M64

        def g(a: int, b: int, c: int, d: int, x: int, y: int) -> None:
            v[a] = (v[a] + v[b] + x) & _M64
            v[d] = _rotr64(v[d] ^ v[a], 32)
            v[c] = (v[c] + v[d]) & _M64
            v[b] = _rotr64(v[b] ^ v[c], 24)
            v[a] = (v[a] + v[b] + y) & _M64
            v[d] = _rotr64(v[d] ^ v[a], 16)
            v[c] = (v[c] + v[d]) & _M64
            v[b] = _rotr64(v[b] ^ v[c], 63)
        for r in range(12):
            s = _SIGMA[r % 10]
            g(0, 4, 8, 12, m[s[0]], m[s[1]]); g(1, 5, 9, 13, m[s[2]], m[s[3]])
            g(2, 6, 10, 14, m[s[4]], m[s[5]]); g(3, 7, 11, 15, m[s[6]], m[s[7]])
            g(0, 5, 10, 15, m[s[8]], m[s[9]]); g(1, 6, 11, 12, m[s[10]], m[s[11]])
            g(2, 7, 8, 13, m[s[12]], m[s[13]]); g(3, 4, 9, 14, m[s[14]], m[s[15]])
        new = [h[i] ^ v[i] ^ v[i + 8] for i in range(8)]
        if h is self._h:
            self._h = new
        return new

    def digest(self) -> bytes:
        h = self._compress(self._buf, final=True, h=list(self._h), t=self._t + len(self._buf))
        return struct.pack("<8Q", *h)[: self.digest_size]

    def hexdigest(self) -> str:
        return self.digest().hex()

    def copy(self) -> "Blake2b":
        c = Blake2b.__new__(Blake2b)
        c.digest_size, c._h, c._t, c._buf = self.digest_size, list(self._h), self._t, self._buf
        return c


# ====================================================================== module-level helpers
def sha256(data: Data = b"", *, pure: bool = False) -> bytes:
    """SHA-256 digest (32 bytes). ``pure=True`` forces the reference implementation."""
    d = _b(data)
    return Sha256(d).digest() if pure else hashlib.sha256(d).digest()


def sha256_hex(data: Data = b"", *, pure: bool = False) -> str:
    return sha256(data, pure=pure).hex()


def blake2b(data: Data = b"", *, digest_size: int = 64, key: Data = b"", salt: Data = b"", person: Data = b"",
            pure: bool = False) -> bytes:
    """BLAKE2b digest of ``digest_size`` bytes (default 64), optionally keyed / salted / personalized."""
    if pure:
        return Blake2b(data, digest_size=digest_size, key=key, salt=salt, person=person).digest()
    Blake2b(digest_size=digest_size, key=key, salt=salt, person=person)    # same parameter validation, same errors
    return hashlib.blake2b(_b(data), digest_size=digest_size, key=_b(key, "key"), salt=_b(salt, "salt"),
                           person=_b(person, "person")).digest()


def blake2b_hex(data: Data = b"", **kw) -> str:
    return blake2b(data, **kw).hex()


_HASHES = {"sha256": (Sha256, SHA256_BLOCK, lambda d: hashlib.sha256(d).digest()),
           "blake2b": (Blake2b, BLAKE2B_BLOCK, lambda d: hashlib.blake2b(d).digest())}


def hmac(key: Data, message: Data, algorithm: str = "sha256", *, pure: bool = False) -> bytes:
    """HMAC (RFC 2104) over ``sha256`` or ``blake2b``: H((K' xor opad) || H((K' xor ipad) || m))."""
    if algorithm not in _HASHES:
        raise CryptoError("UNKNOWN_ALGORITHM", f"hmac algorithm must be one of {sorted(_HASHES)}, got {algorithm!r}")
    cls, block, fast = _HASHES[algorithm]
    k, m = _b(key, "key"), _b(message, "message")
    h = (lambda d: cls(d).digest()) if pure else fast
    if len(k) > block:
        k = h(k)
    k = k.ljust(block, b"\x00")
    inner = h(bytes(x ^ 0x36 for x in k) + m)
    return h(bytes(x ^ 0x5C for x in k) + inner)


def hmac_hex(key: Data, message: Data, algorithm: str = "sha256", *, pure: bool = False) -> str:
    return hmac(key, message, algorithm, pure=pure).hex()


def compare_digest(a: Data, b: Data) -> bool:
    """Constant-time equality for digests/MACs (str and bytes may not be mixed)."""
    if isinstance(a, str) != isinstance(b, str):
        raise CryptoError("BAD_TYPE", "compare_digest needs two str or two bytes values, not a mix")
    return _py_hmac.compare_digest(a if isinstance(a, str) else _b(a), b if isinstance(b, str) else _b(b))


def hex_encode(data: Data) -> str:
    return _b(data).hex()


def hex_decode(text: str) -> bytes:
    if not isinstance(text, str):
        raise CryptoError("BAD_TYPE", f"hex text must be str, got {type(text).__name__}")
    try:
        return bytes.fromhex(text)
    except ValueError as exc:
        raise CryptoError("BAD_HEX", str(exc)) from exc


# ====================================================================== UUID v4 (RFC 4122)
_UUID_RE = re.compile(r"^(?:urn:uuid:)?\{?([0-9a-fA-F]{8})-?([0-9a-fA-F]{4})-?([0-9a-fA-F]{4})-?([0-9a-fA-F]{4})-?([0-9a-fA-F]{12})\}?$")


def uuid4_bytes(random_bytes: Callable[[int], bytes] = os.urandom) -> bytes:
    """16 bytes with the version (4) and variant (10xx) bits set; 122 random bits from ``random_bytes``."""
    raw = bytearray(random_bytes(16))
    if len(raw) != 16:
        raise CryptoError("BAD_PARAM", f"random source returned {len(raw)} bytes, need 16")
    raw[6] = (raw[6] & 0x0F) | 0x40
    raw[8] = (raw[8] & 0x3F) | 0x80
    return bytes(raw)


def _fmt(raw: bytes) -> str:
    h = raw.hex()
    return f"{h[:8]}-{h[8:12]}-{h[12:16]}-{h[16:20]}-{h[20:]}"


def uuid4(random_bytes: Callable[[int], bytes] = os.urandom) -> str:
    """A random UUID in canonical lowercase form, e.g. ``'3f2b8c1e-5d4a-4e7b-9a10-6c2d8e4f1a77'``."""
    return _fmt(uuid4_bytes(random_bytes))


def uuid_parse(text: str) -> bytes:
    """Parse a UUID in canonical, braced, hyphenless or ``urn:uuid:`` form into its 16 bytes."""
    if not isinstance(text, str):
        raise CryptoError("BAD_TYPE", f"uuid must be str, got {type(text).__name__}")
    m = _UUID_RE.match(text.strip())
    if not m:
        raise CryptoError("BAD_UUID", f"not a UUID: {text!r}")
    return bytes.fromhex("".join(m.groups()))


def uuid_version(text: str) -> int:
    return uuid_parse(text)[6] >> 4


def uuid_is_valid(text: object, *, version: Optional[int] = None) -> bool:
    try:
        raw = uuid_parse(text)  # type: ignore[arg-type]
    except CryptoError:
        return False
    if (raw[8] >> 6) != 0b10:       # RFC 4122 variant only
        return False
    return version is None or (raw[6] >> 4) == version


def main() -> None:
    assert sha256_hex("abc") == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
    assert sha256_hex("abc", pure=True) == sha256_hex("abc")
    assert blake2b_hex("abc", pure=True) == blake2b_hex("abc")
    assert hmac_hex("Jefe", "what do ya want for nothing?").startswith("5bdcc146")
    assert uuid_is_valid(uuid4(), version=4)
    print("WHISP-096_OK")
    print("PASS")


if __name__ == "__main__":
    main()
