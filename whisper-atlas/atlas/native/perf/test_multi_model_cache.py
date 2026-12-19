"""Tests for the multi-model resident LRU cache (ATLAS3-141)."""

import os
import sys
import threading

import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import multi_model_cache as mc  # noqa: E402

GB = 1024 ** 3
SIZES = {"fast-4b": int(4.5 * GB), "big-9b": int(9.5 * GB), "tiny": GB // 2,
         "huge": 40 * GB}


class Loader:
    def __init__(self, sizes=SIZES):
        self.sizes = sizes
        self.loads = []

    def __call__(self, name):
        if name not in self.sizes:
            raise KeyError(name)
        self.loads.append(name)
        return {"name": name, "weights": object()}, self.sizes[name]


class Unloader:
    def __init__(self):
        self.calls = []

    def __call__(self, name, model):
        assert model["name"] == name
        self.calls.append(name)


def make(budget_gb=16, sizes=SIZES):
    loader = Loader(sizes)
    unloader = Unloader()
    cache = mc.ResidentModelCache(int(budget_gb * GB), loader, unloader)
    return cache, loader, unloader


# ---- the headline case: 4B and 9B warm together ---------------------------------------------

def test_fast_4b_and_9b_stay_resident_together():
    cache, loader, unloader = make(budget_gb=16)
    cache.acquire("fast-4b")
    cache.release("fast-4b")
    cache.acquire("big-9b")
    cache.release("big-9b")
    assert set(cache.resident()) == {"fast-4b", "big-9b"}
    assert unloader.calls == []


def test_reacquire_is_a_hit_without_reloading():
    cache, loader, _ = make(budget_gb=16)
    cache.acquire("fast-4b")
    cache.release("fast-4b")
    cache.acquire("fast-4b")
    assert loader.loads == ["fast-4b"]
    assert cache.stats.hits == 1 and cache.stats.misses == 1


def test_acquire_returns_the_loaded_model():
    cache, _, _ = make()
    model = cache.acquire("tiny")
    assert model["name"] == "tiny"


# ---- eviction ---------------------------------------------------------------------------------

def test_least_recently_used_idle_model_is_evicted_first():
    cache, _, unloader = make(budget_gb=14)
    cache.acquire("fast-4b"); cache.release("fast-4b")
    cache.acquire("tiny"); cache.release("tiny")
    cache.acquire("big-9b")    # needs 9.5 GB; resident 4.5+0.5 => evict the oldest idle
    assert unloader.calls == ["fast-4b"]
    assert set(cache.resident()) == {"tiny", "big-9b"}


def test_hit_refreshes_recency():
    cache, _, unloader = make(budget_gb=14)
    cache.acquire("fast-4b"); cache.release("fast-4b")
    cache.acquire("tiny"); cache.release("tiny")
    cache.acquire("fast-4b"); cache.release("fast-4b")   # now tiny is the oldest
    cache.acquire("big-9b")
    assert unloader.calls == ["tiny"]


def test_unload_callback_receives_the_model_object():
    cache, _, unloader = make(budget_gb=10)
    cache.acquire("fast-4b"); cache.release("fast-4b")
    cache.acquire("big-9b")
    assert unloader.calls == ["fast-4b"]


def test_eviction_continues_until_the_new_model_fits():
    cache, _, unloader = make(budget_gb=10)
    cache.acquire("tiny"); cache.release("tiny")
    cache.acquire("fast-4b"); cache.release("fast-4b")
    cache.acquire("big-9b")
    assert set(unloader.calls) == {"tiny", "fast-4b"}


def test_used_never_exceeds_budget():
    cache, _, _ = make(budget_gb=10)
    for name in ["fast-4b", "big-9b", "tiny", "fast-4b", "big-9b"]:
        cache.acquire(name)
        cache.release(name)
        assert cache.used <= cache.budget


def test_explicit_evict_unloads_idle_model():
    cache, _, unloader = make()
    cache.acquire("tiny"); cache.release("tiny")
    assert cache.evict("tiny") is True
    assert unloader.calls == ["tiny"] and not cache.is_resident("tiny")


def test_explicit_evict_refuses_pinned_model():
    cache, _, unloader = make()
    cache.acquire("tiny")
    assert cache.evict("tiny") is False
    assert unloader.calls == []


def test_evict_of_absent_model_is_false():
    cache, _, _ = make()
    assert cache.evict("nope") is False


# ---- pinning ----------------------------------------------------------------------------------

def test_pinned_model_is_never_evicted():
    cache, _, unloader = make(budget_gb=10)
    cache.acquire("fast-4b")               # left pinned
    with pytest.raises(mc.CacheFull):
        cache.acquire("big-9b")
    assert unloader.calls == ["big-9b"]      # only the refused newcomer is unloaded
    assert cache.is_resident("fast-4b")


def test_refusal_does_not_evict_any_idle_model():
    cache, _, unloader = make(budget_gb=10)
    cache.acquire("tiny"); cache.release("tiny")    # idle
    cache.acquire("fast-4b")                         # pinned, 4.5 GB
    with pytest.raises(mc.CacheFull):
        cache.acquire("big-9b")                      # 4.5 + 9.5 > 10 even after evicting idle
    assert unloader.calls == ["big-9b"]              # idle tiny was kept; only the newcomer unloaded
    assert cache.is_resident("tiny")


def test_pins_count_nested_acquires():
    cache, _, _ = make()
    cache.acquire("tiny")
    cache.acquire("tiny")
    assert cache.pins("tiny") == 2
    cache.release("tiny")
    assert cache.pins("tiny") == 1


def test_release_without_acquire_rejected():
    cache, _, _ = make()
    with pytest.raises(mc.CacheError, match="without"):
        cache.release("tiny")


def test_over_release_rejected():
    cache, _, _ = make()
    cache.acquire("tiny")
    cache.release("tiny")
    with pytest.raises(mc.CacheError):
        cache.release("tiny")


# ---- refusals and loader errors ------------------------------------------------------------------

def test_model_larger_than_budget_is_refused():
    cache, _, unloader = make(budget_gb=16)
    with pytest.raises(mc.CacheError, match="larger than the budget"):
        cache.acquire("huge")
    assert unloader.calls == ["huge"]    # the just-loaded model is unloaded, not leaked


def test_nonpositive_size_is_refused():
    loader = Loader({"zero": 0})
    cache = mc.ResidentModelCache(GB, loader, Unloader())
    with pytest.raises(mc.CacheError, match="non-positive"):
        cache.acquire("zero")


def test_bad_budget_rejected():
    with pytest.raises(mc.CacheError):
        mc.ResidentModelCache(0, Loader())


def test_loader_failure_propagates_and_leaves_cache_clean():
    cache, _, _ = make()
    with pytest.raises(KeyError):
        cache.acquire("not-a-model")
    assert cache.resident() == []
    assert cache.used == 0


def test_unload_is_optional():
    cache = mc.ResidentModelCache(10 * GB, Loader())
    cache.acquire("fast-4b"); cache.release("fast-4b")
    cache.acquire("big-9b")
    assert set(cache.resident()) == {"big-9b"}


# ---- statistics ---------------------------------------------------------------------------------------

def test_stats_track_hits_misses_loads_and_evictions():
    cache, _, _ = make(budget_gb=10)
    cache.acquire("fast-4b"); cache.release("fast-4b")   # miss, load
    cache.acquire("fast-4b"); cache.release("fast-4b")   # hit
    cache.acquire("big-9b"); cache.release("big-9b")     # miss, load, evicts fast-4b
    s = cache.stats
    assert (s.hits, s.misses, s.loads, s.evictions) == (1, 2, 2, 1)
    assert s.evicted == ["fast-4b"]


# ---- concurrency ------------------------------------------------------------------------------------------

def test_concurrent_acquire_release_keeps_invariants():
    cache, _, _ = make(budget_gb=16)
    errors = []

    def worker(name):
        try:
            for _ in range(50):
                cache.acquire(name)
                cache.release(name)
        except Exception as exc:  # noqa: BLE001
            errors.append(exc)

    threads = [threading.Thread(target=worker, args=(n,))
               for n in ["fast-4b", "big-9b", "tiny", "fast-4b"]]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=10)
    assert errors == []
    assert cache.used <= cache.budget
    assert all(cache.pins(n) == 0 for n in cache.resident())


if __name__ == "__main__":
    code = pytest.main([__file__, "-p", "no:cacheprovider", "-v", *sys.argv[1:]])
    if code == 0:
        print("ATLAS3-141-R2 PASS")
    raise SystemExit(code)
