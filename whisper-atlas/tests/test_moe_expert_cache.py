# ATLAS-367: bounded LRU expert cache tests.
#
# Acceptance: strict byte ceiling across VRAM/RAM tiers with hit/miss
# accounting, deterministic LRU eviction, RAM demotion/promotion, and
# explicit rejection of experts that fit nowhere.
#
# Run: python tests/test_moe_expert_cache.py
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from atlas.moe.expert_cache import (  # noqa: E402
    ExpertCache,
    ExpertCacheError,
    ExpertTooLargeError,
)


def blob(n: int, fill: int = 1) -> bytes:
    return bytes([fill]) * n


def assert_ceiling(cache: ExpertCache):
    s = cache.stats()
    assert s["vram_used_bytes"] <= s["vram_budget_bytes"], s
    assert s["ram_used_bytes"] <= s["ram_budget_bytes"], s


# --------------------------------------------------------------------------
def test_vram_only_ceiling_and_drop_accounting():
    cache = ExpertCache(vram_budget_bytes=100)  # no RAM tier
    cache.put("a", blob(60, 1))
    cache.put("b", blob(60, 2))  # evicts a outright (nowhere to demote)
    assert_ceiling(cache)
    assert cache.tier_of("a") is None and cache.tier_of("b") == "vram"
    assert cache.get("a") is None         # miss
    assert cache.get("b") == blob(60, 2)  # hit
    s = cache.stats()
    assert (s["hits"], s["misses"]) == (1, 1) and s["hit_rate"] == 0.5
    assert s["dropped"] == 1 and s["vram_used_bytes"] == 60


def test_ram_demotion_and_promotion():
    cache = ExpertCache(vram_budget_bytes=100, ram_budget_bytes=200)
    cache.put("a", blob(60, 1))
    cache.put("b", blob(60, 2))  # a demoted to RAM, not dropped
    assert_ceiling(cache)
    assert cache.tier_of("a") == "ram" and cache.tier_of("b") == "vram"

    got = cache.get("a")  # RAM hit -> promote, demoting b to RAM
    assert got == blob(60, 1)
    assert cache.tier_of("a") == "vram" and cache.tier_of("b") == "ram"
    s = cache.stats()
    assert s["promotions"] == 1 and s["demotions"] == 2 and s["dropped"] == 0
    assert s["hits"] == 1 and s["misses"] == 0 and s["hit_rate"] == 1.0
    assert_ceiling(cache)


def test_deterministic_lru_order():
    cache = ExpertCache(vram_budget_bytes=120, ram_budget_bytes=0)
    for name in ("a", "b", "c"):
        cache.put(name, blob(40, ord(name)))
    assert cache.lru_order() == ("a", "b", "c")
    cache.get("a")  # refresh a -> MRU
    assert cache.lru_order() == ("b", "c", "a")
    cache.put("d", blob(40, ord("d")))  # evicts LRU 'b' exactly
    assert cache.lru_order() == ("c", "a", "d")
    assert cache.get("b") is None

    # Same operation sequence on a fresh cache -> identical order/stats.
    twin = ExpertCache(vram_budget_bytes=120, ram_budget_bytes=0)
    for name in ("a", "b", "c"):
        twin.put(name, blob(40, ord(name)))
    twin.get("a")
    twin.put("d", blob(40, ord("d")))
    assert twin.get("b") is None  # same miss the main cache just took
    assert twin.lru_order() == cache.lru_order()
    assert twin.stats() == cache.stats()


def test_hit_miss_rates_and_replace_semantics():
    cache = ExpertCache(vram_budget_bytes=1000, ram_budget_bytes=1000)
    cache.put("x", blob(10, 1))
    cache.put("x", blob(25, 2))  # replace: size and bytes update
    assert cache.get("x") == blob(25, 2)
    assert cache.stats()["vram_used_bytes"] == 25
    cache.get("x"); cache.get("y"); cache.get("x"); cache.get("y"); cache.get("y")
    s = cache.stats()
    # 1 (replace check) + x,y,x,y,y sequence = 3 hits, 3 misses.
    assert (s["hits"], s["misses"]) == (3, 3)
    assert abs(s["hit_rate"] - 0.5) < 1e-12
    assert len(cache) == 1 and "x" in cache and "y" not in cache

    assert cache.remove("x") is True
    assert cache.remove("x") is False
    assert cache.stats()["vram_used_bytes"] == 0


def test_oversize_and_invalid_inputs():
    cache = ExpertCache(vram_budget_bytes=100, ram_budget_bytes=50)
    try:
        cache.put("huge", blob(151))
    except ExpertTooLargeError as exc:
        assert "151" in str(exc)
    else:
        raise AssertionError("oversize expert was cached")
    # 150 bytes fits neither tier alone (100 VRAM / 50 RAM): entries are
    # unsplit, so the binding limit is max(VRAM, RAM), not the sum.
    try:
        cache.put("exact", blob(150, 9))
    except ExpertTooLargeError:
        pass
    else:
        raise AssertionError("expert larger than every tier was cached")
    # Exactly at the largest tier ceiling fits (in the RAM tier here).
    roomy = ExpertCache(vram_budget_bytes=100, ram_budget_bytes=150)
    roomy.put("exact", blob(150, 9))
    assert_ceiling(roomy)
    assert roomy.get("exact") == blob(150, 9)

    for make in (lambda: ExpertCache(0, 0),
                 lambda: ExpertCache(-1),
                 lambda: ExpertCache(True),
                 lambda: cache.put("", blob(1)),
                 lambda: cache.put("z", "not-bytes")):
        try:
            make()
        except ExpertCacheError:
            pass
        else:
            raise AssertionError("expected ExpertCacheError")


def test_strict_ceiling_under_churn():
    cache = ExpertCache(vram_budget_bytes=256, ram_budget_bytes=512)
    for i in range(60):
        cache.put(f"e{i}", blob(64, i % 251))
        assert_ceiling(cache)
        if i % 3 == 0:
            cache.get(f"e{i}")
        assert_ceiling(cache)
    s = cache.stats()
    assert s["vram_used_bytes"] <= 256 and s["ram_used_bytes"] <= 512
    assert s["entries"] == s["vram_entries"] + s["ram_entries"] and s["entries"] > 0
    assert s["entries"] == len(cache)
    cache.clear()
    s = cache.stats()
    assert s["vram_used_bytes"] == 0 and s["ram_used_bytes"] == 0 and s["entries"] == 0


test_vram_only_ceiling_and_drop_accounting()
test_ram_demotion_and_promotion()
test_deterministic_lru_order()
test_hit_miss_rates_and_replace_semantics()
test_oversize_and_invalid_inputs()
test_strict_ceiling_under_churn()

print("ATLAS-367 PASS: LRU expert cache enforces strict VRAM/RAM byte ceilings; deterministic eviction; hit/miss accounting exact")
print("ATLAS367_EXPERT_CACHE_OK")
