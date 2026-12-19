"""Tests for the AI response cache (WHISP-349)."""

from __future__ import annotations

import json
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from whisper_lang.ai.ai_cache import (  # noqa: E402
    PASS_TOKEN,
    AiCache,
    CacheEntry,
    ai_cache,
    default_cache,
    make_key,
    reset_default_cache,
    warm,
)


@pytest.fixture()
def cache(tmp_path):
    return AiCache(tmp_path / "cache")


@pytest.fixture(autouse=True)
def clean_env(monkeypatch):
    monkeypatch.delenv("WHISPER_AI_CACHE", raising=False)
    monkeypatch.delenv("WHISPER_AI_CACHE_DIR", raising=False)
    reset_default_cache()
    yield
    reset_default_cache()


# ------------------------------------------------------------------ keys
def test_make_key_is_stable():
    assert make_key("a", {"b": 1}) == make_key("a", {"b": 1})


def test_make_key_ignores_mapping_order():
    assert make_key({"x": 1, "y": [1, 2]}) == make_key({"y": [1, 2], "x": 1})


def test_make_key_length_prefix_prevents_collisions():
    assert make_key("ab", "c") != make_key("a", "bc")


def test_make_key_distinguishes_types_and_values():
    assert make_key(1) != make_key(2)
    assert make_key("1") != make_key(1)
    assert make_key(True) != make_key(1)


def test_cache_key_includes_model_and_params():
    c = AiCache(None)
    assert c.key("p") != c.key("p", model="other")
    assert c.key("p", temperature=0) != c.key("p", temperature=0.5)
    assert c.key("p", temperature=0) == c.key("p", temperature=0)


def test_unserialisable_param_still_keys():
    class Opaque:
        def __repr__(self):
            return "Opaque()"

    assert isinstance(make_key(Opaque()), str)


# ------------------------------------------------------------------ memory tier
def test_miss_then_hit(cache):
    assert cache.get("nope") is None
    cache.put("k", "v")
    assert cache.get("k") == "v"
    assert cache.stats.misses == 1
    assert cache.stats.hits == 1
    assert cache.stats.hit_rate == 0.5


def test_contains_and_len(cache):
    assert "k" not in cache
    cache.put("k", 1)
    assert "k" in cache
    assert len(cache) == 1


def test_get_entry_returns_metadata(cache):
    cache.put("k", 1, meta={"model": "mock"})
    entry = cache.get_entry("k")
    assert isinstance(entry, CacheEntry)
    assert entry.meta == {"model": "mock"}
    assert entry.created_at > 0


def test_none_values_are_never_cached(cache):
    cache.put("k", None)
    assert cache.get("k") is None


def test_delete_removes_both_tiers(cache):
    cache.put("k", "v")
    assert cache.delete("k") is True
    assert cache.get("k") is None
    assert not (cache.directory / "k.json").exists()
    assert cache.delete("k") is False


def test_clear_empties_directory(cache):
    for i in range(3):
        cache.put(f"k{i}", i)
    assert cache.clear() == 3
    assert list(cache.directory.glob("*.json")) == []
    assert len(cache) == 0


# ------------------------------------------------------------------ ttl
def test_ttl_expiry_in_memory():
    # Memory-only on purpose: a disk write fsyncs, and on Windows that can
    # outlast a tiny TTL before the entry is ever read back.
    c = AiCache(None)
    c.put("k", "v", ttl=0.5)
    assert c.get("k") == "v"
    c.put("short", "v", ttl=0.02)
    time.sleep(0.15)
    assert c.get("short") is None
    assert c.stats.expirations == 1


def test_default_ttl_applies():
    c = AiCache(None, ttl=0.02)
    c.put("k", "v")
    time.sleep(0.15)
    assert c.get("k") is None


def test_prune_removes_expired_entries(cache):
    cache.put("old", 1, ttl=0.02)
    cache.put("new", 2)
    time.sleep(0.15)
    assert cache.prune() >= 1
    assert cache.get("new") == 2


def test_invalid_ttl_rejected():
    with pytest.raises(ValueError):
        AiCache(None, ttl=0)
    with pytest.raises(ValueError):
        AiCache(None, max_entries=0)


# ------------------------------------------------------------------ disk tier
def test_disk_round_trip_across_instances(tmp_path):
    first = AiCache(tmp_path)
    first.put("key1", {"answer": "forty two", "n": 42})
    second = AiCache(tmp_path)
    assert second.get("key1") == {"answer": "forty two", "n": 42}


def test_disk_entry_is_json_with_sorted_keys(tmp_path):
    c = AiCache(tmp_path)
    c.put("k", {"b": 1, "a": 2})
    blob = (tmp_path / "k.json").read_text(encoding="utf-8")
    assert blob.index('"a"') < blob.index('"b"')
    assert json.loads(blob)["value"] == {"a": 2, "b": 1}


def test_corrupt_entry_is_ignored_and_removed(tmp_path):
    (tmp_path / "bad.json").write_text("{not json", encoding="utf-8")
    c = AiCache(tmp_path)
    assert c.get("bad") is None
    assert not (tmp_path / "bad.json").exists()


def test_entry_json_rejects_foreign_payload():
    with pytest.raises(ValueError):
        CacheEntry.from_json('{"hello": 1}')


def test_writes_are_atomic_no_temp_left_behind(tmp_path):
    c = AiCache(tmp_path)
    c.put("k", "v")
    leftovers = [p.name for p in tmp_path.glob(".tmp-*")]
    assert leftovers == []


def test_unicode_payload_round_trip(tmp_path):
    c = AiCache(tmp_path)
    c.put("u", "答案 ✅ 思考")
    assert AiCache(tmp_path).get("u") == "答案 ✅ 思考"


# ------------------------------------------------------------------ eviction
def test_eviction_caps_memory_entries(tmp_path):
    c = AiCache(tmp_path, max_entries=3)
    for i in range(6):
        c.put(f"k{i}", i)
    assert len(c) <= 3
    assert c.stats.evictions >= 3
    assert len(list(tmp_path.glob("*.json"))) <= 3


def test_eviction_keeps_most_recent(cache):
    cache.max_entries = 2
    for i in range(4):
        cache.put(f"k{i}", i)
    assert cache.get("k3") == 3
    assert "k0" not in cache.keys()


def test_no_eviction_when_cap_is_none(tmp_path):
    c = AiCache(tmp_path, max_entries=None)
    for i in range(10):
        c.put(f"k{i}", i)
    assert len(c) == 10


# ------------------------------------------------------------------ disabled
def test_disabled_cache_passes_through(cache):
    cache.enabled = False
    cache.put("k", "v")
    assert cache.get("k") is None
    assert cache.stats.writes == 0


def test_env_disables_default_cache(monkeypatch, tmp_path):
    monkeypatch.setenv("WHISPER_AI_CACHE", "off")
    monkeypatch.setenv("WHISPER_AI_CACHE_DIR", str(tmp_path))
    assert default_cache().enabled is False


def test_default_cache_uses_env_directory(monkeypatch, tmp_path):
    monkeypatch.setenv("WHISPER_AI_CACHE_DIR", str(tmp_path))
    assert default_cache().directory == tmp_path.resolve()


# ------------------------------------------------------------------ call + decorator
def test_call_computes_once(cache):
    calls = {"n": 0}

    def producer():
        calls["n"] += 1
        return "value"

    assert cache.call("k", producer) == "value"
    assert cache.call("k", producer) == "value"
    assert calls["n"] == 1


def test_call_does_not_cache_none(cache):
    calls = {"n": 0}

    def producer():
        calls["n"] += 1
        return None

    cache.call("k", producer)
    cache.call("k", producer)
    assert calls["n"] == 2


def test_decorator_caches_by_arguments(cache):
    calls = {"n": 0}

    @ai_cache(cache=cache)
    def greet(name, punctuation="!"):
        calls["n"] += 1
        return f"hi {name}{punctuation}"

    assert greet("ann") == "hi ann!"
    assert greet("ann") == "hi ann!"
    assert greet("bob") == "hi bob!"
    assert greet("ann", punctuation="?") == "hi ann?"
    assert calls["n"] == 3


def test_decorator_usable_bare(cache):
    calls = {"n": 0}

    @ai_cache
    def twice(x):
        calls["n"] += 1
        return x * 2

    twice(2)
    twice(2)
    assert calls["n"] == 1


def test_decorator_skips_cache_when_disabled(cache):
    calls = {"n": 0}
    cache.enabled = False

    @ai_cache(cache=cache)
    def work(x):
        calls["n"] += 1
        return x

    work(1)
    work(1)
    assert calls["n"] == 2


def test_decorator_preserves_metadata(cache):
    @ai_cache(cache=cache)
    def documented(x):
        """Docstring stays visible."""
        return x

    assert documented.__name__ == "documented"
    assert "stays visible" in documented.__doc__


def test_warm_seeds_entries(cache):
    assert warm([("a", 1), ("b", 2)], cache) == 2
    assert cache.get("a") == 1
    assert cache.get("b") == 2


# ------------------------------------------------------------------ concurrency
def test_concurrent_writes_and_reads(cache):
    errors = []

    def worker(index):
        try:
            for step in range(20):
                key = f"k{index}-{step}"
                cache.put(key, step)
                assert cache.get(key) == step
        except Exception as exc:  # pragma: no cover - surfaced via errors
            errors.append(exc)

    threads = [threading.Thread(target=worker, args=(i,)) for i in range(6)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert errors == []


def test_memory_only_cache_touches_no_directory(tmp_path):
    c = AiCache(None)
    c.put("k", "v")
    assert c.get("k") == "v"
    assert c.directory is None
    assert list(tmp_path.iterdir()) == []


# ------------------------------------------------------------------ entry point
def test_module_runs_and_reports_pass_token():
    proc = subprocess.run(
        [sys.executable, "-m", "whisper_lang.ai.ai_cache"],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        timeout=90,
    )
    assert proc.returncode == 0, proc.stderr
    assert PASS_TOKEN in proc.stdout
    assert "producer calls: 2" in proc.stdout
    assert "cross-instance: {'text': 'cached answer', 'tokens': 12}" in proc.stdout
