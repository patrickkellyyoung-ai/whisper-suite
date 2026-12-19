"""Acceptance tests for WHISP-426: ``std.kv`` SQLite-backed ACID key-value store."""
import sys
import threading
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from whisper_lang.stdlib.kv_lib import DELETED, KVError, KVStore, open_store  # noqa: E402


def test_basic_crud_types_and_count(tmp_path):
    with KVStore(tmp_path / "db.sqlite") as store:
        assert store.get("missing") is None
        assert store.get("missing", "fallback") == "fallback"
        assert store.exists("missing") is False

        values = {"name": "whisper", "count": 7, "ratio": 0.5, "enabled": True,
                  "empty": None, "nested": {"tags": ["a", "b"], "depth": {"n": 1}},
                  "unicode": "naive cafe"}
        for key, value in values.items():
            store.put(key, value)
        for key, value in values.items():
            assert store.get(key) == value
            assert store.exists(key) is True

        assert store.count() == len(values)
        store.put("count", 8)
        assert store.get("count") == 8 and store.count() == len(values)
        assert store.delete("enabled") is True
        assert store.delete("enabled") is False
        assert store.exists("enabled") is False
        assert store.clear() == len(values) - 1
        assert store.count() == 0


def test_prefix_scans_and_ordering(tmp_path):
    with KVStore(tmp_path / "db.sqlite") as store:
        for key in ("job:2", "job:1", "job:10", "app:name", "job_extra", "job%pct"):
            store.put(key, key.upper())
        assert store.keys() == ["app:name", "job%pct", "job:1", "job:10", "job:2", "job_extra"]
        assert store.keys("job:") == ["job:1", "job:10", "job:2"]
        assert store.keys("job%") == ["job%pct"]
        assert store.keys("job_") == ["job_extra"]
        pairs = store.items("job:")
        assert pairs[0] == ("job:1", "JOB:1")
        assert store.keys("nothing") == []


def test_ttl_expiry_and_lazy_purge(tmp_path):
    with KVStore(tmp_path / "db.sqlite") as store:
        store.put("short", "lived", ttl=0.08)
        store.put("long", "lived", ttl=30)
        assert store.get("short") == "lived"
        time.sleep(0.12)
        assert store.get("short") is None
        assert store.exists("short") is False
        assert store.get("long") == "lived"
        assert store.keys("sh") == []
        store.put("again", "v", ttl=0.05)
        time.sleep(0.08)
        assert store.purge_expired() == 1
        assert store.purge_expired() == 0
        store.put("persist", 1, ttl=0.05)
        store.put("persist", 2)
        time.sleep(0.08)
        assert store.get("persist") == 2, "re-put without ttl must clear the expiry"


def test_transaction_commit_and_rollback(tmp_path):
    with KVStore(tmp_path / "db.sqlite") as store:
        with store.transaction() as txn:
            txn.put("a", 1)
            txn.put("b", 2)
            assert txn.get("a") == 1
            assert txn.keys() == ["a", "b"]
        assert store.get("a") == 1 and store.get("b") == 2

        with pytest.raises(RuntimeError):
            with store.transaction() as txn:
                txn.put("a", 99)
                txn.delete("b")
                txn.put("c", 3)
                raise RuntimeError("business rule failed")
        assert store.get("a") == 1, "rollback must restore overwritten value"
        assert store.get("b") == 2, "rollback must restore deleted value"
        assert store.exists("c") is False

        with pytest.raises(KVError) as error:
            with store.transaction():
                with store.transaction():
                    pass
        assert error.value.code == "nested_transaction"


def test_set_many_is_atomic_and_validates_first(tmp_path):
    with KVStore(tmp_path / "db.sqlite") as store:
        store.put("keep", "old")
        store.set_many({"keep": "new", "add": [1, 2, 3]}, ttl=None)
        assert store.get("keep") == "new" and store.get("add") == [1, 2, 3]

        with pytest.raises(KVError) as error:
            store.set_many({"good": 1, "bad": {1, 2}})
        assert error.value.code == "not_serializable"
        assert store.exists("good") is False, "validation must happen before any write"
        with pytest.raises(KVError):
            store.set_many({"x": 1}, ttl=0)


def test_increment_no_lost_updates(tmp_path):
    with KVStore(tmp_path / "db.sqlite") as store:
        assert store.increment("runs") == 1
        assert store.increment("runs", 4) == 5
        assert store.increment("other", 2, start=10) == 12
        assert store.get("runs") == 5
        store.put("label", "text")
        with pytest.raises(KVError) as error:
            store.increment("label")
        assert error.value.code == "value_type"


def test_versions_compare_and_set(tmp_path):
    with KVStore(tmp_path / "db.sqlite") as store:
        assert store.set_if_version("cfg", None, {"mode": "a"}) is True
        assert store.version("cfg") == 1
        assert store.set_if_version("cfg", None, {"mode": "b"}) is False
        assert store.set_if_version("cfg", 1, {"mode": "b"}) is True
        assert store.version("cfg") == 2
        assert store.compare_and_set("cfg", {"mode": "b"}, {"mode": "c"}) is True
        assert store.get("cfg") == {"mode": "c"}
        assert store.compare_and_set("cfg", {"mode": "b"}, {"mode": "d"}) is False
        assert store.get("cfg") == {"mode": "c"}
        assert store.compare_and_set("absent", None, "created") is False
        assert store.version("absent") is None
        store.delete("cfg")
        assert store.version("cfg") is None
        store.put("cfg", 1)
        assert store.version("cfg") == 1


def test_update_is_atomic_and_can_delete(tmp_path):
    with KVStore(tmp_path / "db.sqlite") as store:
        assert store.update("total", lambda current: (current or 0) + 5) == 5
        assert store.update("total", lambda current: current * 2) == 10
        assert store.get("total") == 10
        assert store.update("total", lambda _current: DELETED) is DELETED
        assert store.exists("total") is False


def test_durability_across_reopen(tmp_path):
    path = tmp_path / "durable" / "store.sqlite"
    with open_store(path) as store:
        store.put("persisted", {"n": 1})
        assert store.path == str(path)
    assert path.exists()
    with KVStore(path) as reopened:
        assert reopened.get("persisted") == {"n": 1}
        reopened.put("persisted", {"n": 2})
    with KVStore(path) as third:
        assert third.get("persisted") == {"n": 2}


def test_isolation_between_connections(tmp_path):
    path = tmp_path / "shared.sqlite"
    writer = KVStore(path)
    reader = KVStore(path)
    try:
        writer.put("k", "before")
        assert reader.get("k") == "before"
        with writer.transaction() as txn:
            txn.put("k", "during")
            assert txn.get("k") == "during"
            assert reader.get("k") == "before", "uncommitted writes must not be visible"
        assert reader.get("k") == "during"
    finally:
        writer.close()
        reader.close()


def test_concurrent_increments_are_serialised(tmp_path):
    path = tmp_path / "concurrent.sqlite"
    KVStore(path).close()
    failures = []

    def worker():
        try:
            with KVStore(path, timeout=20) as store:
                for _ in range(25):
                    store.increment("counter")
        except BaseException as exc:  # pragma: no cover - surfaced below
            failures.append(exc)

    threads = [threading.Thread(target=worker) for _ in range(4)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=60)
    assert not failures, failures
    with KVStore(path) as store:
        assert store.get("counter") == 100


def test_invalid_keys_values_and_closed_store(tmp_path):
    store = KVStore(tmp_path / "db.sqlite")
    with pytest.raises(KVError) as error:
        store.put("", 1)
    assert error.value.code == "key_empty"
    with pytest.raises(KVError) as error:
        store.put(42, 1)
    assert error.value.code == "key_type"
    with pytest.raises(KVError) as error:
        store.put("k" * 5000, 1)
    assert error.value.code == "key_too_long"
    with pytest.raises(KVError) as error:
        store.put("obj", {1: "non-string key"})
    assert error.value.code == "not_serializable"
    with pytest.raises(KVError) as error:
        store.put("nan", float("nan"))
    assert error.value.code == "not_serializable"
    with pytest.raises(KVError) as error:
        store.put("ttl", 1, ttl=0)
    assert error.value.code == "ttl"
    assert store.get("ttl", "absent") == "absent"
    store.close()
    with pytest.raises(KVError) as error:
        store.get("k")
    assert error.value.code == "closed"


def test_memory_stores_are_isolated():
    first = KVStore()
    second = KVStore()
    try:
        first.put("k", 1)
        assert first.get("k") == 1
        assert second.get("k") is None
    finally:
        first.close()
        second.close()


def main() -> None:
    import inspect
    import tempfile
    checks = [value for name, value in sorted(globals().items()) if name.startswith("test_")]
    for check in checks:
        if inspect.signature(check).parameters:
            with tempfile.TemporaryDirectory() as folder:
                check(Path(folder))
        else:
            check()
    print("WHISP-426 KV TESTS PASSED (%d tests)" % len(checks))


if __name__ == "__main__":
    main()
