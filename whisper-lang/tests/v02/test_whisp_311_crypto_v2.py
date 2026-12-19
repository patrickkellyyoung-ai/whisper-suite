"""WHISP-311 acceptance: RFC test vectors for std.crypto v2."""
import hashlib
import hmac as hmac_mod
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from whisper_lang.stdlib.crypto_v2 import (  # noqa: E402
    CryptoError, constant_time_eq, hash_password, hmac_sign, hmac_sign_hex,
    hmac_verify, pbkdf2, sha512_hex, verify_password,
)


def test_sha512_known_vector():
    # FIPS 180-4 example: SHA-512("abc")
    assert sha512_hex("abc") == (
        "ddaf35a193617abacc417349ae20413112e6fa4e8"
        "9a97ea20a9eeee64b55d39a2192992a274fc1a83"
        "6ba3c23a3feebbd454d4423643ce80e2a9ac94fa"
        "54ca49f")
    assert sha512_hex(b"abc") == hashlib.sha512(b"abc").hexdigest()


def test_hmac_rfc4231_vectors():
    # RFC 4231 Test Case 1 (HMAC-SHA-256): key = 20 x 0x0b, data "Hi There"
    key = b"\x0b" * 20
    assert hmac_sign_hex(key, b"Hi There") == (
        "b0344c61d8db38535ca8afceaf0bf12b"
        "881dc200c9833da726e9376c2e32cff7")
    # RFC 4231 Test Case 2: key "Jefe"
    assert hmac_sign_hex("Jefe", "what do ya want for nothing?") == (
        "5bdcc146bf60754e6a042426089575c7"
        "5a003f089d2739839dec58b964ec3843")
    # Cross-check against stdlib hmac on random-ish fixed inputs.
    expected = hmac_mod.new(b"key", b"message", hashlib.sha256).digest()
    assert hmac_sign(b"key", b"message") == expected


def test_hmac_verify_and_constant_time_eq():
    mac = hmac_sign("secret-key", "payload")
    assert hmac_verify("secret-key", "payload", mac) is True
    assert hmac_verify("secret-key", "payload", mac.hex()) is False  # hex != raw bytes
    assert hmac_verify("wrong-key", "payload", mac) is False
    assert hmac_verify("secret-key", "tampered", mac) is False
    assert constant_time_eq(b"\x00" * 32, b"\x00" * 32) is True
    assert constant_time_eq("abc", "abd") is False
    assert constant_time_eq("abc", "abcd") is False  # length mismatch, no crash
    assert constant_time_eq("", "") is True


def test_pbkdf2_rfc6070_vectors():
    # RFC 6070 PBKDF2-HMAC-SHA1 vectors (iterations >= our 1000 floor via 4096).
    assert pbkdf2("password", "salt", 4096, dklen=20, hash_name="sha1").hex() == (
        "4b007901b765489abead49d926f721d065a429c1")
    # SHA-256 cross-check against hashlib.
    expected = hashlib.pbkdf2_hmac("sha256", b"hunter2", b"\x01\x02salt",
                                   2000, 32)
    assert pbkdf2("hunter2", b"\x01\x02salt", 2000) == expected


def test_pbkdf2_parameter_guards():
    with pytest.raises(CryptoError, match="iterations"):
        pbkdf2("p", "s", 999)  # below the 1000 floor: refused
    with pytest.raises(CryptoError):
        pbkdf2("p", "s", 2000, dklen=0)
    with pytest.raises(CryptoError):
        pbkdf2("p", "", 2000)  # empty salt refused
    with pytest.raises(CryptoError):
        pbkdf2("p", "s", 2000, hash_name="md5")
    with pytest.raises(CryptoError):
        hmac_sign("k", "m", digest="md5")
    with pytest.raises(CryptoError):
        constant_time_eq(123, b"x")  # type: ignore[arg-type]


def test_password_records_round_trip():
    record = hash_password("correct horse battery staple", iterations=2000)
    assert record.startswith("pbkdf2-sha256$2000$")
    assert verify_password("correct horse battery staple", record) is True
    assert verify_password("Tr0ub4dor", record) is False
    assert verify_password("correct horse battery staple", "garbage-record") is False
    assert verify_password("x", "") is False
    # Tampered hash field fails closed.
    tampered = record[:-2] + ("AA" if not record.endswith("AA") else "BB")
    assert verify_password("correct horse battery staple", tampered) is False
    other = hash_password("correct horse battery staple", iterations=2000)
    assert other != record  # fresh random salt per record


if __name__ == "__main__":
    rc = pytest.main([__file__, "-v"])
    if rc == 0:
        print("PASS: SHA-512/HMAC RFC vectors match; PBKDF2 guards hold; password records verify")
        print("WHISP-311 PASS: std.crypto v2 (HMAC-SHA256, PBKDF2, constant-time eq)")
    raise SystemExit(rc)
