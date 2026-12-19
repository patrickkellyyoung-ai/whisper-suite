import sqlite3
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from whisper_lang.stdlib.cache_lib import Cache, CacheError
from whisper_lang.stdlib import cache_lib


def test_true_lru_access_and_updates_evict_least_recently_used():
    with Cache(max_size=2) as cache:
        cache.set("a", 1)
        cache.set("b", 2)
        assert cache.get("a") == 1
        cache.set("c", 3)
        assert cache.get("b", "missing") == "missing"
        cache.set("a", 10)
        cache.set("d", 4)
        assert cache.get("c") is None
        assert cache.get("a") == 10 and cache.get("d") == 4 and cache.size == 2


def test_absolute_ttl_expiry_and_expired_entries_do_not_evict_live_data():
    now = [1000.0]
    with Cache(max_size=2, clock=lambda: now[0]) as cache:
        cache.set("expiring", "old", ttl=5)
        cache.set("live", "keep")
        now[0] = 1004
        assert cache.get("expiring") == "old"
        now[0] = 1005
        cache.set("new", "fresh")
        assert cache.get("expiring") is None
        assert cache.get("live") == "keep" and cache.get("new") == "fresh"
        cache.set("instant", "never visible", ttl=0)
        assert cache.get("instant") is None and cache.size == 2


def test_real_wall_clock_disk_ttl_expires_across_reopen(tmp_path):
    path = tmp_path / "cache.db"
    with Cache(db_path=path) as cache:
        cache.set("short", {"actual": "disk value"}, ttl=0.2)
        cache.set("permanent", 42)
        assert cache.get("short") == {"actual": "disk value"}
    time.sleep(0.25)
    with Cache(db_path=path) as reopened:
        assert reopened.get("short", "expired") == "expired"
        assert reopened.get("permanent") == 42 and reopened.size == 1


def test_persistent_instances_share_transactional_lru_order(tmp_path):
    path = tmp_path / "shared.db"
    with Cache(3, db_path=path) as a, Cache(3, db_path=path) as b:
        a.set("first", 1)
        a.set("second", 2)
        assert b.get("first") == 1
        a.set("third", 3)
        b.set("fourth", 4)
        assert a.get("second") is None
        assert a.get("first") == 1 and b.get("third") == 3 and a.size == b.size == 3
    with Cache(3, db_path=path) as reopened:
        assert reopened.get("fourth") == 4


def test_producer_and_consumer_mutation_cannot_change_cached_json_snapshots():
    with Cache() as cache:
        value = {"paths": ["original.py"]}
        cache.set("snapshot", value)
        value["paths"].append("changed.py")
        fetched = cache.get("snapshot")
        assert fetched == {"paths": ["original.py"]}
        fetched["paths"].append("consumer.py")
        assert cache.get("snapshot") == {"paths": ["original.py"]}
        cache.set("null", None)
        sentinel = object()
        assert cache.get("null", sentinel) is None and cache.get("missing", sentinel) is sentinel


def test_real_threads_preserve_distinct_cached_messages():
    with Cache(64) as cache:
        def worker(index):
            value = {"index": index, "tokens": [index, index + 1]}
            cache.set(str(index), value)
            return cache.get(str(index))

        with ThreadPoolExecutor(max_workers=8) as pool:
            results = list(pool.map(worker, range(32)))
        assert results == [{"index": i, "tokens": [i, i + 1]} for i in range(32)]
        assert cache.size == 32


def test_corrupted_disk_json_is_an_error_not_a_cache_miss(tmp_path):
    path = tmp_path / "cache.db"
    with Cache(db_path=path) as cache:
        cache.set("stored", {"valid": "value"})
        with sqlite3.connect(path) as other:
            other.execute("UPDATE whisper_cache_entries SET value_json='broken JSON' WHERE key='stored'")
        with pytest.raises(CacheError) as error:
            cache.get("stored", "false success")
        assert error.value.code == "CORRUPT_CACHE"


def test_invalid_values_ttls_capacity_and_closed_cache_fail_explicitly(tmp_path):
    with Cache(2, db_path=tmp_path / "capacity.db") as cache:
        cache.set("valid", "keep")
        for ttl in (-1, float("nan"), float("inf"), True):
            with pytest.raises(CacheError):
                cache.set("invalid", "value", ttl)
        for value in (object(), float("nan")):
            with pytest.raises(CacheError):
                cache.set("invalid", value)
        with pytest.raises(CacheError) as error:
            Cache(3, db_path=tmp_path / "capacity.db")
        assert error.value.code == "CAPACITY_MISMATCH"
        assert cache.get("valid") == "keep" and cache.size == 1
    with pytest.raises(CacheError) as error:
        cache.get("valid")
    assert error.value.code == "CACHE_CLOSED"


def test_module_level_get_set_and_explicit_deletion():
    cache_lib.set("test-318-module", {"answer": 42})
    assert cache_lib.get("test-318-module") == {"answer": 42}
    with Cache() as cache:
        cache.set("remove", 1)
        assert cache.delete("remove") and not cache.delete("remove")
        cache.set("clear", 2)
        cache.clear()
        assert cache.size == 0


def main() -> int:
    result = pytest.main([__file__, "-q"])
    if result == 0:
        print("WHISP_318_TESTS_OK")
    return result


if __name__ == "__main__":
    raise SystemExit(main())
