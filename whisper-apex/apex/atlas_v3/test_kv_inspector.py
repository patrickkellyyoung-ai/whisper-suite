"""Tests for the ATLAS v3 KV-cache inspector and flush (APEX2-069)."""

import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import kv_inspector as kv  # noqa: E402


class MemStore:
    """In-memory PrefixStore used as the real backing for these tests."""

    def __init__(self, entries):
        self._items = {e.key: e for e in entries}
        self.dropped = []

    def entries(self):
        return list(self._items.values())

    def drop(self, key):
        entry = self._items.pop(key)
        self.dropped.append(key)
        return entry.bytes_used


class Clock:
    def __init__(self, t=1000.0):
        self.t = t

    def __call__(self):
        return self.t


def E(key, tokens=10, size=100, hits=0, last=1000.0):
    return kv.PrefixEntry(key=key, token_count=tokens, bytes_used=size, hits=hits, last_used=last)


def _inspector(entries, now=1000.0):
    store = MemStore(entries)
    return kv.KVInspector(store, Clock(now)), store


def test_prefix_key_is_deterministic():
    assert kv.prefix_key([1, 2, 3]) == kv.prefix_key([1, 2, 3])


def test_prefix_key_depends_on_order():
    assert kv.prefix_key([1, 2, 3]) != kv.prefix_key([3, 2, 1])


def test_prefix_key_is_sha256_hex():
    key = kv.prefix_key([42])
    assert len(key) == 64
    int(key, 16)


def test_prefix_key_handles_negative_ids():
    assert kv.prefix_key([-1]) != kv.prefix_key([1])


def test_list_entries_most_recent_first():
    insp, _ = _inspector([E("a", last=10), E("b", last=30), E("c", last=20)])
    assert [e.key for e in insp.list_entries()] == ["b", "c", "a"]


def test_inspect_found_and_missing():
    insp, _ = _inspector([E("abc", tokens=7)])
    assert insp.inspect("abc").token_count == 7
    assert insp.inspect("zzz") is None


def test_report_totals():
    insp, _ = _inspector([
        E("a", tokens=10, size=100, hits=2),
        E("b", tokens=20, size=300, hits=0),
    ])
    r = insp.report()
    assert r.entries == 2
    assert r.total_bytes == 400
    assert r.total_tokens == 30
    assert r.total_hits == 2


def test_report_hit_rate_counts_reused_prefixes():
    insp, _ = _inspector([E("a", hits=1), E("b", hits=0), E("c", hits=5), E("d", hits=0)])
    assert insp.report().hit_rate_pct == pytest.approx(50.0)


def test_report_empty_cache():
    insp, _ = _inspector([])
    r = insp.report()
    assert r.entries == 0
    assert r.hit_rate_pct == 0.0
    assert r.largest == ()


def test_report_largest_sorted_and_limited():
    insp, _ = _inspector([E("s", size=1), E("l", size=900), E("m", size=50)])
    r = insp.report(top=2)
    assert [e.key for e in r.largest] == ["l", "m"]


def test_report_rejects_negative_top():
    insp, _ = _inspector([])
    with pytest.raises(ValueError):
        insp.report(top=-1)


def test_preview_flush_drops_nothing():
    insp, store = _inspector([E("a"), E("b")])
    preview = insp.preview_flush()
    assert preview.dropped == 2
    assert store.dropped == []


def test_flush_refused_without_confirm_token():
    insp, store = _inspector([E("a")])
    with pytest.raises(kv.FlushRefusedError):
        insp.flush("yes")
    with pytest.raises(kv.FlushRefusedError):
        insp.flush("")
    assert store.dropped == []


def test_flush_all_with_confirmation():
    insp, store = _inspector([E("a", size=100), E("b", size=250)])
    result = insp.flush(kv.CONFIRM_TOKEN)
    assert result.dropped == 2
    assert result.freed_bytes == 350
    assert set(result.keys) == {"a", "b"}
    assert insp.list_entries() == []


def test_flush_by_prefix_only_matching_keys():
    insp, store = _inspector([E("sys-1"), E("sys-2"), E("usr-1")])
    result = insp.flush(kv.CONFIRM_TOKEN, prefix="sys-")
    assert set(result.keys) == {"sys-1", "sys-2"}
    assert [e.key for e in insp.list_entries()] == ["usr-1"]


def test_flush_by_idle_age_keeps_recent_entries():
    insp, store = _inspector(
        [E("old", last=100.0), E("fresh", last=990.0)], now=1000.0
    )
    result = insp.flush(kv.CONFIRM_TOKEN, idle_s=60.0)
    assert result.keys == ("old",)
    assert [e.key for e in insp.list_entries()] == ["fresh"]


def test_flush_idle_boundary_is_inclusive():
    insp, _ = _inspector([E("edge", last=940.0)], now=1000.0)
    assert insp.preview_flush(idle_s=60.0).dropped == 1


def test_flush_prefix_and_idle_both_must_match():
    insp, _ = _inspector([
        E("sys-old", last=0.0),
        E("sys-new", last=999.0),
        E("usr-old", last=0.0),
    ], now=1000.0)
    result = insp.flush(kv.CONFIRM_TOKEN, prefix="sys-", idle_s=60.0)
    assert result.keys == ("sys-old",)


def test_flush_frees_bytes_reported_by_store():
    insp, store = _inspector([E("a", size=4096)])
    result = insp.flush(kv.CONFIRM_TOKEN)
    assert result.freed_bytes == 4096
    assert store.dropped == ["a"]


def test_flush_nothing_matching_is_zero():
    insp, store = _inspector([E("a")])
    result = insp.flush(kv.CONFIRM_TOKEN, prefix="none-")
    assert result.dropped == 0
    assert result.freed_bytes == 0
    assert store.dropped == []


def test_negative_idle_rejected():
    insp, _ = _inspector([E("a")])
    with pytest.raises(ValueError):
        insp.preview_flush(idle_s=-1)


def test_preview_matches_real_flush():
    insp, _ = _inspector([E("a", size=10, last=0.0), E("b", size=20, last=999.0)], now=1000.0)
    preview = insp.preview_flush(idle_s=100.0)
    real = insp.flush(kv.CONFIRM_TOKEN, idle_s=100.0)
    assert preview.keys == real.keys
    assert preview.freed_bytes == real.freed_bytes


def test_full_flow_inspect_then_flush_then_report():
    insp, _ = _inspector([E("x", size=500, hits=3), E("y", size=100, hits=0)])
    assert insp.report().total_bytes == 600
    insp.flush(kv.CONFIRM_TOKEN, prefix="x")
    after = insp.report()
    assert after.entries == 1
    assert after.total_bytes == 100
    assert after.hit_rate_pct == 0.0


if __name__ == "__main__":
    import pytest as _pytest

    code = _pytest.main([__file__, "-p", "no:cacheprovider", "-v", *sys.argv[1:]])
    if code == 0:
        print("APEX2-069-R2 PASS")
    raise SystemExit(code)
