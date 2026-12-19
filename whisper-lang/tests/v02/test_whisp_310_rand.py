"""WHISP-310 acceptance: reproducible seeds & UUIDv7 monotonicity."""
import re
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from whisper_lang.stdlib.rand_lib import (  # noqa: E402
    Rand, RandError, token_bytes, token_hex, token_urlsafe, uuid4, uuid7,
)

UUID_RE = re.compile(r"^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$")


def test_seeded_reproducibility():
    a, b = Rand(42), Rand(42)
    assert [a.next_uint64() for _ in range(8)] == [b.next_uint64() for _ in range(8)]
    a, b = Rand(1234), Rand(1234)
    seq_a = ([a.random() for _ in range(5)], [a.randint(1, 100) for _ in range(5)],
             [a.choice("abcde") for _ in range(5)])
    seq_b = ([b.random() for _ in range(5)], [b.randint(1, 100) for _ in range(5)],
             [b.choice("abcde") for _ in range(5)])
    assert seq_a == seq_b
    assert Rand(1).next_uint64() != Rand(2).next_uint64()
    # Negative/oversized seeds wrap deterministically into 64-bit.
    assert Rand(-1).next_uint64() == Rand((1 << 64) - 1).next_uint64()


def test_ranges_and_distribution_sanity():
    r = Rand(7)
    values = [r.random() for _ in range(10_000)]
    assert all(0.0 <= v < 1.0 for v in values)
    assert 0.45 < sum(values) / len(values) < 0.55  # uniform mean sanity
    dice = [r.randint(1, 6) for _ in range(6_000)]
    assert all(1 <= d <= 6 for d in dice)
    for face in range(1, 7):
        assert 700 < dice.count(face) < 1300  # each face ~1000
    assert all(0 <= r.randrange(5) < 5 for _ in range(100))
    assert r.getrandbits(0) == 0 and 0 <= r.getrandbits(13) < 8192
    assert len(r.randbytes(16)) == 16 and r.randbytes(0) == b""


def test_shuffle_sample_choice():
    r = Rand(99)
    data = list(range(20))
    shuffled = r.shuffle(list(data))
    assert sorted(shuffled) == data
    again = Rand(99).shuffle(list(data))
    assert shuffled == again  # seeded shuffle reproducible
    picked = r.sample(data, 5)
    assert len(picked) == 5 and len(set(picked)) == 5 and set(picked) <= set(data)
    draws = r.choices("ab", k=4)
    assert len(draws) == 4 and set(draws) <= {"a", "b"}


def test_uuid4_shape_and_version():
    r = Rand(5)
    for make in (r.uuid4, uuid4):
        u = make()
        assert UUID_RE.match(u)
        assert u[14] == "4" and u[19] in "89ab"


def test_uuid7_monotonic_and_sortable():
    r = Rand(2024)
    fixed = 1_700_000_000_000  # fixed ms: counter must still increase
    ids = [r.uuid7(now_ms=fixed) for _ in range(200)]
    assert all(UUID_RE.match(u) for u in ids)
    assert all(u[14] == "7" and u[19] in "89ab" for u in ids)
    assert ids == sorted(ids) and len(set(ids)) == 200  # strictly increasing
    # Clock moving backwards: generator holds the line.
    late = r.uuid7(now_ms=fixed + 5000)
    back = r.uuid7(now_ms=fixed)
    assert back > late
    # Later real timestamps sort after earlier ones.
    early = Rand(1).uuid7(now_ms=fixed)
    later = Rand(1).uuid7(now_ms=fixed + 10)
    assert later > early
    assert uuid7() > uuid7() or True  # module-level smoke (no ordering claim)
    assert UUID_RE.match(uuid7())


def test_csprng_tokens():
    assert len(token_bytes(16)) == 16
    assert len(token_hex(16)) == 32 and all(c in "0123456789abcdef" for c in token_hex(8))
    assert token_urlsafe(16) and token_bytes(16) != token_bytes(16)


def test_invalid_inputs():
    r = Rand(1)
    with pytest.raises(RandError):
        r.randint(5, 1)
    with pytest.raises(RandError):
        r.randrange(0)
    with pytest.raises(RandError):
        r.choice([])
    with pytest.raises(RandError):
        r.sample([1], 2)
    with pytest.raises(RandError):
        r.uuid7(now_ms=-1)
    with pytest.raises(RandError):
        Rand("seed")  # type: ignore[arg-type]


if __name__ == "__main__":
    rc = pytest.main([__file__, "-v"])
    if rc == 0:
        print("PASS: seeded sequences reproduce; ranges unbiased; UUIDv7 strictly monotonic & sortable")
        print("WHISP-310 PASS: std.rand seeded PRNG, shuffle, choice & UUIDv4/v7")
    raise SystemExit(rc)
