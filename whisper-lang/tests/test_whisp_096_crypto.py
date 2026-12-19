"""WHISP-096 acceptance tests: crypto hashing & UUID utilities.

Acceptance: "pytest tests/test_whisp_096_crypto.py matches NIST SHA-256 test vectors."
Published vectors (NIST FIPS 180-4 examples, RFC 7693 Appendix A, RFC 4231) are hard-coded as the independent standard;
the pure-Python reference implementations are additionally compared with the native hashlib path on thousands of
randomized inputs that straddle every block boundary.
"""
import hashlib
import hmac as py_hmac
import random
import re
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # project root, so `python tests/...py` also works

from whisper_lang.stdlib import crypto_lib as c
from whisper_lang.stdlib.crypto_lib import CryptoError

# ---------------------------------------------------------------- published vectors
NIST_SHA256 = [
    (b"", "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"),
    (b"abc", "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"),
    (b"abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq",
     "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1"),
    (b"abcdefghbcdefghicdefghijdefghijkefghijklfghijklmghijklmnhijklmnoijklmnopjklmnopqklmnopqrlmnopqrsmnopqrstnopqrstu",
     "cf5b16a778af8380036ce59e7b0492370b249b11e8f07a51afac45037afee9d1"),
]
MILLION_A = "cdc76e5c9914fb9281a1c7e284d73e67f1809a48a497200e046d39ccc7112cd0"
BLAKE2B_ABC = ("ba80a53f981c4d0d6a2797b69f12f6e94c212f14685ac4b74b12bb6fdbffa2d1"
               "7d87c5392aab792dc252d5de4533cc9518d38aa8dbf1925ab92386edd4009923")
BLAKE2B_EMPTY = ("786a02f742015903c6c6fd852552d272912f4740e15847618a86e217f71f5419"
                 "d25e1031afee585313896444934eb04b903a685b1448b755d56f701afe9be2ce")
RFC4231 = [  # (key, data, HMAC-SHA-256)
    (b"\x0b" * 20, b"Hi There", "b0344c61d8db38535ca8afceaf0bf12b881dc200c9833da726e9376c2e32cff7"),
    (b"Jefe", b"what do ya want for nothing?", "5bdcc146bf60754e6a042426089575c75a003f089d2739839dec58b964ec3843"),
    (b"\xaa" * 20, b"\xdd" * 50, "773ea91e36800e46854db8ebd09181a72959098b3ef8c122d9635514ced565fe"),
    (bytes(range(1, 26)), b"\xcd" * 50, "82558a389a443c0ea4cc819899f2083a85f0faa3e578f8077a2e3ff46729665b"),
    (b"\xaa" * 131, b"Test Using Larger Than Block-Size Key - Hash Key First",
     "60e431591ee0b67f0d8a26aacbf5b77f8e0bc6213728c5140546040f0ee37f54"),
]


# ---------------------------------------------------------------- SHA-256
@pytest.mark.parametrize("pure", [False, True])
@pytest.mark.parametrize("msg,expected", NIST_SHA256)
def test_nist_sha256_vectors(msg, expected, pure):
    assert c.sha256_hex(msg, pure=pure) == expected
    assert c.sha256(msg, pure=pure) == bytes.fromhex(expected)


def test_nist_one_million_a_native_and_pure():
    assert c.sha256_hex(b"a" * 1_000_000) == MILLION_A
    h = c.Sha256()
    for _ in range(1000):                        # fed in 1000 pieces: the incremental path
        h.update(b"a" * 1000)
    assert h.hexdigest() == MILLION_A


def test_round_constants_are_derived_correctly():
    assert c._K[0] == 0x428A2F98 and c._K[1] == 0x71374491 and c._K[63] == 0xC67178F2
    assert c._H0[0] == 0x6A09E667 and c._H0[7] == 0x5BE0CD19
    assert len(c._K) == 64 and c._P64[-1] == 311


def test_pure_sha256_equals_native_at_every_block_boundary():
    rnd = random.Random(96)
    lengths = list(range(0, 260)) + [511, 512, 513, 1000, 1023, 1024, 1025]
    for n in lengths:
        data = bytes(rnd.getrandbits(8) for _ in range(n))
        assert c.Sha256(data).digest() == hashlib.sha256(data).digest(), n


def test_incremental_updates_in_any_chunking_equal_one_shot():
    rnd = random.Random(7)
    data = bytes(rnd.getrandbits(8) for _ in range(700))
    want = hashlib.sha256(data).hexdigest()
    for _ in range(60):
        h, i = c.Sha256(), 0
        while i < len(data):
            step = rnd.choice([0, 1, 3, 31, 63, 64, 65, 128, 200])
            h.update(data[i:i + step]); i += step
            if step == 0 and rnd.random() < .3:
                i += 1; h.update(data[i - 1:i])
        assert h.hexdigest() == want


def test_digest_does_not_consume_state_and_copy_is_independent():
    h = c.Sha256(b"hello ")
    first = h.hexdigest()
    assert h.hexdigest() == first
    fork = h.copy()
    h.update(b"world")
    fork.update(b"there")
    assert h.hexdigest() == hashlib.sha256(b"hello world").hexdigest()
    assert fork.hexdigest() == hashlib.sha256(b"hello there").hexdigest()
    assert first == hashlib.sha256(b"hello ").hexdigest()


def test_str_is_utf8_and_bytes_like_inputs_are_accepted():
    assert c.sha256_hex("héllo €") == hashlib.sha256("héllo €".encode("utf-8")).hexdigest()
    for obj in (b"abc", bytearray(b"abc"), memoryview(b"abc"), "abc"):
        assert c.sha256_hex(obj) == NIST_SHA256[1][1]


# ---------------------------------------------------------------- BLAKE2b
@pytest.mark.parametrize("pure", [False, True])
def test_rfc7693_blake2b_vectors(pure):
    assert c.blake2b_hex(b"abc", pure=pure) == BLAKE2B_ABC
    assert c.blake2b_hex(b"", pure=pure) == BLAKE2B_EMPTY


def test_pure_blake2b_equals_native_at_every_block_boundary():
    rnd = random.Random(2)
    for n in list(range(0, 300)) + [383, 384, 385, 512, 1000]:
        data = bytes(rnd.getrandbits(8) for _ in range(n))
        assert c.Blake2b(data).digest() == hashlib.blake2b(data).digest(), n


def test_blake2b_digest_sizes_keys_salt_person_match_native():
    rnd = random.Random(3)
    data = bytes(rnd.getrandbits(8) for _ in range(333))
    for size in range(1, 65):
        assert c.Blake2b(data, digest_size=size).digest() == hashlib.blake2b(data, digest_size=size).digest(), size
    for klen in (0, 1, 16, 63, 64):
        key = bytes(rnd.getrandbits(8) for _ in range(klen))
        for msg in (b"", b"x", data[:127], data[:128], data):
            got = c.Blake2b(msg, key=key, digest_size=48).digest()
            assert got == hashlib.blake2b(msg, key=key, digest_size=48).digest(), (klen, len(msg))
    got = c.Blake2b(data, salt=b"salt-16-bytes!!!", person=b"whisper-lang-096", digest_size=32).digest()
    assert got == hashlib.blake2b(data, salt=b"salt-16-bytes!!!", person=b"whisper-lang-096", digest_size=32).digest()
    assert c.blake2b(data, key=b"k", salt=b"s", person=b"p", digest_size=20) == c.blake2b(
        data, key=b"k", salt=b"s", person=b"p", digest_size=20, pure=True)


def test_blake2b_incremental_split_at_every_position():
    data = bytes(range(256)) + bytes(range(44))        # 300 bytes: crosses two block boundaries
    want = hashlib.blake2b(data, key=b"key").hexdigest()
    for cut in range(0, len(data) + 1):
        h = c.Blake2b(key=b"key")
        h.update(data[:cut]); h.update(data[cut:])
        assert h.hexdigest() == want, cut
    h = c.Blake2b(b"ab")
    d1 = h.hexdigest()
    assert h.hexdigest() == d1 and h.copy().update(b"c").hexdigest() == hashlib.blake2b(b"abc").hexdigest()
    assert h.hexdigest() == hashlib.blake2b(b"ab").hexdigest()


def test_blake2b_parameter_validation_is_identical_on_both_paths():
    for kw in ({"digest_size": 0}, {"digest_size": 65}, {"digest_size": True}, {"digest_size": 1.5},
               {"key": b"k" * 65}, {"salt": b"s" * 17}, {"person": b"p" * 17}):
        for pure in (False, True):
            with pytest.raises(CryptoError) as ei:
                c.blake2b(b"x", pure=pure, **kw)
            assert ei.value.code == "BAD_PARAM", (kw, pure)


# ---------------------------------------------------------------- HMAC
@pytest.mark.parametrize("pure", [False, True])
@pytest.mark.parametrize("key,data,expected", RFC4231)
def test_rfc4231_hmac_sha256_vectors(key, data, expected, pure):
    assert c.hmac_hex(key, data, "sha256", pure=pure) == expected


def test_hmac_matches_python_hmac_for_both_algorithms_on_random_inputs():
    rnd = random.Random(4231)
    for _ in range(150):
        key = bytes(rnd.getrandbits(8) for _ in range(rnd.choice([0, 1, 20, 63, 64, 65, 127, 128, 129, 300])))
        msg = bytes(rnd.getrandbits(8) for _ in range(rnd.choice([0, 1, 55, 64, 200])))
        for algo, mod in (("sha256", hashlib.sha256), ("blake2b", hashlib.blake2b)):
            want = py_hmac.new(key, msg, mod).digest()
            assert c.hmac(key, msg, algo) == want, (algo, len(key), len(msg))
            assert c.hmac(key, msg, algo, pure=True) == want


def test_hmac_str_inputs_and_errors():
    assert c.hmac_hex("Jefe", "what do ya want for nothing?") == RFC4231[1][2]
    with pytest.raises(CryptoError) as ei:
        c.hmac(b"k", b"m", "md5")
    assert ei.value.code == "UNKNOWN_ALGORITHM"
    with pytest.raises(CryptoError) as ei:
        c.hmac(123, b"m")
    assert ei.value.code == "BAD_TYPE"


def test_hmac_depends_on_key_and_message():
    base = c.hmac(b"key", b"message")
    assert c.hmac(b"kez", b"message") != base and c.hmac(b"key", b"messagf") != base
    assert c.hmac(b"key", b"message", "blake2b") != base


# ---------------------------------------------------------------- helpers
def test_compare_digest_and_hex_helpers():
    d = c.sha256(b"abc")
    assert c.compare_digest(d, bytes(d)) and not c.compare_digest(d, c.sha256(b"abd"))
    assert c.compare_digest("ab", "ab") and not c.compare_digest("ab", "ac") and not c.compare_digest(b"a", b"ab")
    with pytest.raises(CryptoError):
        c.compare_digest("ab", b"ab")
    assert c.hex_decode(c.hex_encode(b"\x00\xffabc")) == b"\x00\xffabc"
    for bad in ("zz", "abc"):
        with pytest.raises(CryptoError) as ei:
            c.hex_decode(bad)
        assert ei.value.code == "BAD_HEX"
    with pytest.raises(CryptoError):
        c.hex_decode(b"00")


def test_wrong_types_are_rejected_not_coerced():
    for bad in (123, None, 1.5, ["a"], {"a": 1}):
        with pytest.raises(CryptoError) as ei:
            c.sha256(bad)
        assert ei.value.code == "BAD_TYPE"
        with pytest.raises(CryptoError):
            c.Blake2b(bad)


# ---------------------------------------------------------------- UUID v4
CANON = re.compile(r"^[0-9a-f]{8}-[0-9a-f]{4}-4[0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}$")


def test_uuid4_format_version_and_variant_bits():
    for _ in range(5000):
        u = c.uuid4()
        assert CANON.match(u), u
        assert c.uuid_version(u) == 4 and c.uuid_is_valid(u, version=4)
        raw = c.uuid_parse(u)
        assert raw[6] >> 4 == 4 and raw[8] >> 6 == 0b10


def test_uuid4_is_unique_and_the_122_random_bits_look_random():
    raws = [c.uuid4_bytes() for _ in range(4000)]
    assert len({r for r in raws}) == 4000
    ones = [0] * 128
    for r in raws:
        v = int.from_bytes(r, "big")
        for bit in range(128):
            ones[bit] += (v >> bit) & 1
    fixed = {c_ for c_ in range(128) if ones[c_] in (0, 4000)}
    assert len(fixed) == 6, fixed                      # exactly the 4 version bits + 2 variant bits are constant
    for bit in range(128):
        if bit not in fixed:
            assert 1700 < ones[bit] < 2300, (bit, ones[bit])


def test_uuid4_with_injected_random_source_is_deterministic():
    u = c.uuid4(lambda n: bytes(range(n)))
    assert u == "00010203-0405-4607-8809-0a0b0c0d0e0f"
    assert c.uuid4(lambda n: b"\xff" * n) == "ffffffff-ffff-4fff-bfff-ffffffffffff"
    assert c.uuid4(lambda n: b"\x00" * n) == "00000000-0000-4000-8000-000000000000"
    with pytest.raises(CryptoError) as ei:
        c.uuid4(lambda n: b"short")
    assert ei.value.code == "BAD_PARAM"


def test_uuid_parse_accepts_standard_spellings_and_rejects_the_rest():
    base = "3f2b8c1e-5d4a-4e7b-9a10-6c2d8e4f1a77"
    raw = bytes.fromhex(base.replace("-", ""))
    for form in (base, base.upper(), base.replace("-", ""), "{" + base + "}", "urn:uuid:" + base, "  " + base + " "):
        assert c.uuid_parse(form) == raw, form
    for bad in ("", "not-a-uuid", base[:-1], base + "0", "3f2b8c1e-5d4a-4e7b-9a10-6c2d8e4f1a7g", base.replace("-", "_")):
        with pytest.raises(CryptoError) as ei:
            c.uuid_parse(bad)
        assert ei.value.code == "BAD_UUID", bad
        assert c.uuid_is_valid(bad) is False
    with pytest.raises(CryptoError) as ei:
        c.uuid_parse(12345)
    assert ei.value.code == "BAD_TYPE" and c.uuid_is_valid(None) is False


def test_uuid_validity_checks_version_and_rfc_variant():
    v1 = "c232ab00-9414-11ec-b3c8-9e6bdeced846"       # a real v1 UUID
    assert c.uuid_is_valid(v1) and c.uuid_version(v1) == 1 and not c.uuid_is_valid(v1, version=4)
    assert not c.uuid_is_valid("3f2b8c1e-5d4a-4e7b-0a10-6c2d8e4f1a77")   # variant bits 00: not RFC 4122
    assert c.uuid_is_valid("3f2b8c1e-5d4a-4e7b-9a10-6c2d8e4f1a77", version=4)


if __name__ == "__main__":
    rc = pytest.main([__file__, "-v", "-p", "no:cacheprovider"])
    if rc == 0:
        print("WHISP-096 PASS: SHA-256/BLAKE2b/HMAC match NIST, RFC 7693 and RFC 4231 vectors; UUIDv4 verified")
    raise SystemExit(rc)
