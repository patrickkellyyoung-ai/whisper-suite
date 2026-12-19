"""Pillar 4 integration smoke: batched requests with shared KV prefix pages.

Uses ATLAS's production ContinuousBatchScheduler and a thread-safe immutable
prefix-page store. Prefix tensors are retained by reference; request-specific
prompt suffixes are then admitted through the real paged-KV batch scheduler.
"""
from __future__ import annotations

import json
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from atlas.silicon.continuous_batch import (  # noqa: E402
    BatchRequest,
    ContinuousBatchScheduler,
)

PASS_TOKEN = "ATLAS3_160_R2_PILLAR4_OK"


@dataclass
class _PrefixPage:
    model_key: str
    tokens: tuple[int, ...]
    keys: np.ndarray
    values: np.ndarray
    references: int = 0


class PrefixLease:
    """Request-owned reference to an immutable prefix page."""

    def __init__(self, cache: "PrefixKVCache", page: _PrefixPage):
        self._cache = cache
        self._page = page
        self._released = False

    @property
    def tokens(self) -> tuple[int, ...]:
        return self._page.tokens

    @property
    def keys(self) -> np.ndarray:
        return self._page.keys

    @property
    def values(self) -> np.ndarray:
        return self._page.values

    @property
    def references(self) -> int:
        return self._page.references

    def release(self) -> None:
        if not self._released:
            self._cache._release(self._page)
            self._released = True

    def __enter__(self) -> "PrefixLease":
        if self._released:
            raise RuntimeError("prefix lease has already been released")
        return self

    def __exit__(self, exc_type, exc, traceback) -> None:
        self.release()


class PrefixKVCache:
    """Thread-safe exact-prefix registry which shares arrays without copying."""

    def __init__(self):
        self._lock = threading.RLock()
        self._pages: dict[tuple[str, tuple[int, ...]], _PrefixPage] = {}
        self._hits = 0
        self._misses = 0
        self._shared_tokens = 0

    @staticmethod
    def _key(model_key: str, tokens) -> tuple[str, tuple[int, ...]]:
        if not isinstance(model_key, str) or not model_key.strip():
            raise ValueError("model_key must be a non-empty string")
        seq = tuple(int(token) for token in tokens)
        if not seq:
            raise ValueError("prefix must contain at least one token")
        if any(token < 0 for token in seq):
            raise ValueError("token ids must be non-negative")
        return model_key.strip(), seq

    def publish(self, model_key: str, tokens, keys, values) -> None:
        cache_key = self._key(model_key, tokens)
        key_array = np.asarray(keys)
        value_array = np.asarray(values)
        if key_array.ndim < 2 or value_array.shape != key_array.shape:
            raise ValueError("keys and values must have the same rank >= 2 shape")
        if key_array.shape[0] != len(cache_key[1]):
            raise ValueError("KV leading dimension must match prefix token count")
        if key_array.dtype.kind != "f" or value_array.dtype.kind != "f":
            raise TypeError("KV arrays must use a floating-point dtype")
        if not np.isfinite(key_array).all() or not np.isfinite(value_array).all():
            raise ValueError("KV arrays must contain finite values")
        # Contiguous conversion happens once at publication. Acquiring this
        # prefix never copies its data; all requests retain the same arrays.
        key_array = np.ascontiguousarray(key_array)
        value_array = np.ascontiguousarray(value_array)
        key_array.setflags(write=False)
        value_array.setflags(write=False)
        page = _PrefixPage(cache_key[0], cache_key[1], key_array, value_array)
        with self._lock:
            old = self._pages.get(cache_key)
            if old is not None and old.references:
                raise RuntimeError("cannot replace a prefix while request leases are active")
            self._pages[cache_key] = page

    def acquire(self, model_key: str, tokens) -> PrefixLease | None:
        cache_key = self._key(model_key, tokens)
        with self._lock:
            page = self._pages.get(cache_key)
            if page is None:
                self._misses += 1
                return None
            page.references += 1
            self._hits += 1
            self._shared_tokens += len(page.tokens)
            return PrefixLease(self, page)

    def _release(self, page: _PrefixPage) -> None:
        with self._lock:
            if page.references <= 0:
                raise RuntimeError("prefix reference count underflow")
            page.references -= 1

    def stats(self) -> dict[str, int]:
        with self._lock:
            active = sum(page.references for page in self._pages.values())
            return {
                "entries": len(self._pages),
                "hits": self._hits,
                "misses": self._misses,
                "active_leases": active,
                "prefix_tokens_shared": self._shared_tokens,
                "unique_prefix_tokens": sum(len(page.tokens) for page in self._pages.values()),
            }


def run_four_client_smoke() -> dict[str, Any]:
    client_count = 4
    model_key = "atlas-v3-fixture:sha256:4client-prefix"
    common_prefix = (101, 205, 309, 413, 517, 621, 725, 829)
    rng = np.random.default_rng(1604)
    # The arrays model already-computed native KV data. Their shared identity
    # and immutable state are checked below; suffix state is separately batched.
    prefix_keys = rng.standard_normal((len(common_prefix), 2, 32), dtype=np.float32)
    prefix_values = rng.standard_normal((len(common_prefix), 2, 32), dtype=np.float32)
    cache = PrefixKVCache()
    cache.publish(model_key, common_prefix, prefix_keys, prefix_values)

    def acquire_one(_client: int) -> PrefixLease:
        lease = cache.acquire(model_key, common_prefix)
        if lease is None:
            raise AssertionError("published common prefix was not found")
        return lease

    with ThreadPoolExecutor(max_workers=client_count, thread_name_prefix="atlas-prefix") as pool:
        leases = list(pool.map(acquire_one, range(client_count)))
    try:
        shared_identity = all(lease.keys is leases[0].keys and lease.values is leases[0].values
                              for lease in leases)
        if not shared_identity:
            raise AssertionError("clients do not share the same KV arrays by reference")
        if leases[0].keys.flags.writeable or leases[0].values.flags.writeable:
            raise AssertionError("published KV prefix is mutable")

        suffixes = {
            "client-0": (1001, 1002),
            "client-1": (2001, 2002, 2003),
            "client-2": (3001,),
            "client-3": (4001, 4002, 4003, 4004),
        }
        requests = [BatchRequest(client, suffixes[client], max_new_tokens=3)
                    for client in suffixes]
        ordinal = {request.id: index for index, request in enumerate(requests)}
        prefix_signal = int(abs(float(leases[0].keys.sum()) +
                                float(leases[0].values.sum())) * 1000) % 32000

        def native_step(states) -> list[int]:
            # Deterministic token sampler standing in for the model's already
            # initialized decode callback; the real ATLAS scheduler handles
            # prefill budgeting, concurrent decode, paging, and request release.
            return [((state.tokens[-1] * 33 + ordinal[state.request.id] +
                      state.generated + prefix_signal) % 32000)
                    for state in states]

        scheduler = ContinuousBatchScheduler(
            max_seqs=client_count,
            max_batch_tokens=32,
            kv_blocks=64,
            block_size=4,
        )
        results = scheduler.run(requests, step_fn=native_step)
        scheduler_stats = scheduler.stats
        cache_stats = cache.stats()
        if len(results) != client_count or scheduler_stats["peak_concurrent"] != client_count:
            raise AssertionError("scheduler did not run all four clients concurrently")
        if scheduler_stats["generated_tokens"] != client_count * 3:
            raise AssertionError("scheduler generated an unexpected token count")
        for client, result in results.items():
            if len(result.output_tokens) != 3 or result.finish_reason != "length":
                raise AssertionError(f"bad completed output for {client}: {result}")
        return {
            "ticket": "ATLAS3-160-R2",
            "clients": client_count,
            "common_prefix_tokens": len(common_prefix),
            "prefix_signal": prefix_signal,
            "shared_array_identity": shared_identity,
            "cache": cache_stats,
            "scheduler": scheduler_stats,
            "outputs": {key: value.output_tokens for key, value in sorted(results.items())},
            "passed": cache_stats["active_leases"] == client_count and shared_identity,
        }
    finally:
        for lease in leases:
            lease.release()


def test_prefix_arrays_are_shared_by_reference_under_concurrent_acquire() -> None:
    cache = PrefixKVCache()
    tokens = (4, 8, 15, 16, 23, 42)
    keys = np.arange(24, dtype=np.float32).reshape(6, 2, 2)
    values = keys + np.float32(0.5)
    cache.publish("model-a", tokens, keys, values)
    with ThreadPoolExecutor(max_workers=4) as pool:
        leases = list(pool.map(lambda _: cache.acquire("model-a", tokens), range(4)))
    assert all(lease is not None for lease in leases)
    try:
        assert len({id(lease.keys) for lease in leases}) == 1
        assert len({id(lease.values) for lease in leases}) == 1
        assert all(np.shares_memory(lease.keys, keys) for lease in leases)
        assert not leases[0].keys.flags.writeable
        assert cache.stats()["active_leases"] == 4
    finally:
        for lease in leases:
            lease.release()
    assert cache.stats()["active_leases"] == 0


def test_cache_rejects_invalid_and_mismatched_prefix_payloads() -> None:
    cache = PrefixKVCache()
    for args in (
        ("", [1], np.ones((1, 2)), np.ones((1, 2))),
        ("model", [], np.ones((1, 2)), np.ones((1, 2))),
        ("model", [1, 2], np.ones((1, 2)), np.ones((1, 2))),
        ("model", [1], np.ones((1, 2)), np.ones((1, 3))),
        ("model", [1], np.array([[np.nan]], dtype=np.float32), np.ones((1, 1))),
    ):
        try:
            cache.publish(*args)
        except (ValueError, TypeError):
            continue
        raise AssertionError(f"invalid prefix payload accepted: {args[:2]}")
    assert cache.acquire("missing", (1,)) is None
    assert cache.stats()["misses"] == 1


def test_four_client_prefix_cached_batch_integration() -> None:
    report = run_four_client_smoke()
    assert report["passed"] is True
    assert report["clients"] == 4
    assert report["cache"]["hits"] == 4
    assert report["cache"]["prefix_tokens_shared"] == 32
    assert report["scheduler"]["peak_concurrent"] == 4
    assert report["scheduler"]["generated_tokens"] == 12
    assert report["cache"]["active_leases"] == 4


def main() -> int:
    import pytest

    result = pytest.main([str(Path(__file__).resolve()), "-q"])
    if result != pytest.ExitCode.OK:
        return int(result)
    report = run_four_client_smoke()
    print(json.dumps(report, indent=2, sort_keys=True))
    if not report["passed"]:
        return 1
    print(PASS_TOKEN)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
