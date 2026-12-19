"""WHISP-443 acceptance: std.bloom Bloom filter & HyperLogLog.

Run: python tests/v02/test_whisp_443_sketch.py
"""
from __future__ import annotations

import math
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from whisper_lang.stdlib.sketch_lib import BloomFilter, HyperLogLog  # noqa: E402


def test_bloom_sizing_math():
    f = BloomFilter(capacity=1000, false_positive=0.01)
    ln2 = math.log(2)
    expected_m = math.ceil(-1000 * math.log(0.01) / (ln2 * ln2))
    assert f.m == expected_m, (f.m, expected_m)
    assert f.k == max(1, round((expected_m / 1000) * ln2))
    f2 = BloomFilter(capacity=100, false_positive=0.5)
    assert f2.k >= 1 and f2.m >= 1


def test_bloom_no_false_negatives():
    f = BloomFilter(capacity=500, false_positive=0.01)
    items = [f"user:{i}" for i in range(500)]
    for it in items:
        f.add(it)
    assert all(it in f for it in items)
    assert len(f) == 500 and f.bits_set() > 0


def test_bloom_empirical_fpr_bounded():
    f = BloomFilter(capacity=1000, false_positive=0.01)
    for i in range(1000):
        f.add(f"member:{i}")
    probes = 4000
    fp = sum(1 for i in range(probes) if f"stranger:{i}" in f)
    rate = fp / probes
    # designed 1%; deterministic hashing -> allow generous 4x bound
    assert rate < 0.04, (fp, rate)
    assert f.expected_fpr(1000) < 0.02


def test_bloom_estimated_count_close():
    f = BloomFilter(capacity=1000, false_positive=0.01)
    for i in range(800):
        f.add(f"item-{i}")
    est = f.estimated_count()
    assert abs(est - 800) / 800 < 0.15, est


def test_bloom_serialization_roundtrip():
    f = BloomFilter(capacity=200, false_positive=0.05)
    for i in range(50):
        f.add(i)  # non-string items hashed canonically
    with tempfile.TemporaryDirectory() as td:
        path = Path(td) / "bloom.json"
        f.save(path)
        g = BloomFilter.load(path)
    assert (g.m, g.k) == (f.m, f.k) and len(g) == len(f)
    assert all(i in g for i in range(50))
    assert g.to_dict() == f.to_dict()


def test_hll_small_cardinality():
    h = HyperLogLog(p=12)
    for i in range(10):
        h.add(f"e{i}")
    est = h.estimate()
    assert abs(est - 10) / 10 < 0.3, est
    empty = HyperLogLog()
    assert empty.estimate() == 0.0


def test_hll_large_cardinality_accuracy():
    h = HyperLogLog(p=12)
    for i in range(10000):
        h.add(f"event:{i}")
    est = h.estimate()
    assert abs(est - 10000) / 10000 < 0.08, est  # ~1.6% std-err design; 8% is loose


def test_hll_duplicates_dont_inflate():
    h = HyperLogLog(p=10)
    for i in range(100):
        h.add(f"x{i}")
    before = list(h._registers)
    for i in range(100):
        h.add(f"x{i}")
    assert list(h._registers) == before


def test_hll_merge_equals_combined():
    a, b = HyperLogLog(p=12), HyperLogLog(p=12)
    for i in range(500):
        a.add(f"a{i}")
    for i in range(500):
        b.add(f"b{i}")
    merged = a.merge(b)
    direct = HyperLogLog(p=12)
    for i in range(500):
        direct.add(f"a{i}")
        direct.add(f"b{i}")
    assert list(merged._registers) == list(direct._registers)
    assert abs(merged.estimate() - direct.estimate()) < 1e-9
    try:
        a.merge(HyperLogLog(p=10))
    except ValueError:
        pass
    else:
        raise AssertionError("expected ValueError merging different p")


def test_hll_serialization_and_precision_effect():
    h = HyperLogLog(p=14)
    for i in range(2000):
        h.add(i)
    with tempfile.TemporaryDirectory() as td:
        path = Path(td) / "hll.json"
        h.save(path)
        g = HyperLogLog.load(path)
    assert g.p == 14 and list(g._registers) == list(h._registers)
    assert g.estimate() == h.estimate()
    coarse = HyperLogLog(p=4)
    for i in range(2000):
        coarse.add(i)
    # coarser precision still lands in a sane band for 2000 distinct
    assert 1200 < coarse.estimate() < 3200, coarse.estimate()


def test_validation():
    for fn in (
        lambda: BloomFilter(capacity=0),
        lambda: BloomFilter(false_positive=0),
        lambda: BloomFilter(false_positive=1.5),
        lambda: HyperLogLog(p=3),
        lambda: HyperLogLog(p=19),
    ):
        try:
            fn()
        except ValueError:
            pass
        else:
            raise AssertionError("expected ValueError")


def test_item_types_and_repr():
    f = BloomFilter(capacity=100)
    for item in ("s", b"bytes", 42, 3.5, ("tuple", 1), None):
        f.add(item)
        assert item in f
    h = HyperLogLog()
    h.add("x")
    assert "HyperLogLog(p=12" in repr(h) and "BloomFilter(m=" in repr(f)


def main() -> int:
    tests = [v for k, v in sorted(globals().items())
             if k.startswith("test_") and callable(v)]
    for t in tests:
        t()
        print(f"  ok {t.__name__}")
    print(f"WHISP-443 PASS: std.bloom/HLL ({len(tests)} tests) - sketches verified")
    print("WHISP443_SKETCH_OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
