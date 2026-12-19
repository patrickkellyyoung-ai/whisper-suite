"""WHISP-311: std.crypto v2 — HMAC-SHA256, PBKDF2, constant-time compare.

Builds on the v1 helpers (``crypto_lib``) with the primitives v2
programs need: SHA-512 digests, HMAC signing/verification, PBKDF2 key
derivation with parameter validation, a constant-time equality helper
for digests/MACs (length differences don't leak via early exit), and
self-describing password records (``verify_password`` re-derives with
the stored parameters and compares in constant time).
"""
from __future__ import annotations

import base64
import hashlib
import hmac
import os

_PBKDF2_HASHES = ("sha1", "sha256", "sha512")
_MIN_PBKDF2_ITERATIONS = 1000


class CryptoError(ValueError):
    pass


def _bytes(value, what: str) -> bytes:
    if isinstance(value, str):
        return value.encode("utf-8")
    if isinstance(value, (bytes, bytearray)):
        return bytes(value)
    raise CryptoError(f"{what} must be str or bytes, got {type(value).__name__}")


def sha512(data) -> bytes:
    return hashlib.sha512(_bytes(data, "data")).digest()


def sha512_hex(data) -> str:
    return hashlib.sha512(_bytes(data, "data")).hexdigest()


def hmac_sign(key, msg, digest: str = "sha256") -> bytes:
    if digest not in ("sha256", "sha512", "sha1"):
        raise CryptoError(f"unsupported HMAC digest {digest!r}")
    return hmac.new(_bytes(key, "key"), _bytes(msg, "msg"), digest).digest()


def hmac_sign_hex(key, msg, digest: str = "sha256") -> str:
    return hmac_sign(key, msg, digest).hex()


def constant_time_eq(a, b) -> bool:
    """Constant-time equality for bytes/str (digests, MACs, tokens)."""
    ab, bb = _bytes(a, "a"), _bytes(b, "b")
    # compare_digest handles unequal lengths without content-dependent
    # early exit; lengths themselves are not secret for fixed-size digests.
    return hmac.compare_digest(ab, bb)


def hmac_verify(key, msg, expected, digest: str = "sha256") -> bool:
    return constant_time_eq(hmac_sign(key, msg, digest), _bytes(expected, "expected"))


def pbkdf2(password, salt, iterations: int, dklen: int = 32,
           hash_name: str = "sha256") -> bytes:
    if hash_name not in _PBKDF2_HASHES:
        raise CryptoError(f"unsupported PBKDF2 hash {hash_name!r}")
    if not isinstance(iterations, int) or iterations < _MIN_PBKDF2_ITERATIONS:
        raise CryptoError(
            f"iterations must be an int >= {_MIN_PBKDF2_ITERATIONS} "
            f"(got {iterations!r}); weak KDF parameters are refused")
    if not isinstance(dklen, int) or dklen <= 0:
        raise CryptoError(f"dklen must be a positive int, got {dklen!r}")
    salt_b = _bytes(salt, "salt")
    if not salt_b:
        raise CryptoError("salt must not be empty")
    return hashlib.pbkdf2_hmac(hash_name, _bytes(password, "password"),
                               salt_b, iterations, dklen)


def hash_password(password, iterations: int = 600_000, salt: bytes | None = None) -> str:
    """Self-describing record: pbkdf2-sha256$<iter>$<salt b64>$<hash b64>."""
    salt_b = os.urandom(16) if salt is None else _bytes(salt, "salt")
    derived = pbkdf2(password, salt_b, iterations, dklen=32, hash_name="sha256")
    return "pbkdf2-sha256${}${}${}".format(
        iterations,
        base64.b64encode(salt_b).decode("ascii"),
        base64.b64encode(derived).decode("ascii"))


def verify_password(password, record: str) -> bool:
    """Re-derive with the record's parameters; constant-time compare.
    Malformed records (or wrong parameters) simply return False."""
    if not isinstance(record, str):
        return False
    parts = record.split("$")
    if len(parts) != 4 or parts[0] != "pbkdf2-sha256":
        return False
    try:
        iterations = int(parts[1])
        salt = base64.b64decode(parts[2], validate=True)
        expected = base64.b64decode(parts[3], validate=True)
        derived = pbkdf2(password, salt, iterations, dklen=len(expected),
                         hash_name="sha256")
    except Exception:
        return False
    return constant_time_eq(derived, expected)
