import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from atlas.kv.prefix_cache import PrefixCache


def test_repeated_prefix_is_exact_and_skips_prefill():
    cache = PrefixCache()
    prompt = [11, 22, 33, 44, 55]
    first, first_s = cache.prefill(prompt)
    second, second_s = cache.prefill(prompt)
    assert first == second
    assert second_s == 0.0
    assert first_s > 0.0
    started = __import__("time").perf_counter()
    for _ in range(20):
        cache.prefill(prompt)
    hit = (__import__("time").perf_counter() - started) / 20
    assert first_s / hit > 3.0


def test_longer_turn_keeps_the_cached_prefix():
    cache = PrefixCache()
    base = [1, 2, 3, 4]
    logits, _ = cache.prefill(base)
    extended, elapsed = cache.prefill(base + [8])
    matched, _blocks, cached = cache.lookup(base)
    assert matched == len(base)
    assert cached == logits
    assert extended != logits
    assert elapsed > 0.0
