"""WHISP-402 acceptance: lazy pull semantics, combinators, close, conversion."""
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from whisper_lang.runtime.py_iter_bridge import (  # noqa: E402
    IterBridgeError, LazyIter, from_whisper_iter, to_lazy_iter,
)
from whisper_lang.vm.values import Int, List as WList, Str  # noqa: E402


def _counting_source(pulled):
    def gen():
        for i in range(100):
            pulled.append(i)
            yield i
    return gen()


def test_lazy_no_prefetch():
    pulled = []
    it = LazyIter(_counting_source(pulled))
    assert pulled == []  # construction pulls nothing
    assert next(it) == 0 and pulled == [0]
    assert next(it) == 1 and pulled == [0, 1]
    assert it.yielded == 2
    assert it.collect(limit=3) == [2, 3, 4]
    # collect(limit) stops exactly at the limit, iterator still usable.
    assert pulled == [0, 1, 2, 3, 4]
    assert next(it) == 5


def test_infinite_stream_with_take():
    def naturals():
        n = 0
        while True:
            yield n
            n += 1
    assert LazyIter(naturals()).take(5).collect() == [0, 1, 2, 3, 4]
    assert to_lazy_iter(naturals()).map(lambda x: x * x).take(4).collect() == [0, 1, 4, 9]


def test_combinators_chain():
    result = (LazyIter(range(20))
              .filter(lambda x: x % 2 == 0)
              .map(lambda x: x + 1)
              .skip(2)
              .take(3)
              .collect())
    assert result == [5, 7, 9]
    flat = LazyIter([1, 2, 3]).flat_map(lambda x: [x, -x]).collect()
    assert flat == [1, -1, 2, -2, 3, -3]
    assert LazyIter([]).first("fallback") == "fallback"
    assert LazyIter([7, 8]).count() == 2
    with pytest.raises(IterBridgeError):
        LazyIter([1]).take(-1)
    with pytest.raises(IterBridgeError):
        LazyIter([1]).flat_map(lambda x: 5).collect()


def test_close_propagates_to_generator():
    cleaned = []

    def gen():
        try:
            yield 1
            yield 2
            yield 3
        finally:
            cleaned.append(True)

    it = LazyIter(gen())
    assert next(it) == 1
    it.close()
    assert cleaned == [True]  # finally ran: generator really closed
    assert it.closed
    it.close()  # idempotent
    with pytest.raises(StopIteration):
        next(it)
    with LazyIter(gen()) as managed:
        assert next(managed) == 1
    assert cleaned == [True, True]  # context manager closed it too


def test_source_errors_wrapped_or_stopped():
    def bad():
        yield 1
        raise RuntimeError("boom")

    it = LazyIter(bad())
    assert next(it) == 1
    with pytest.raises(IterBridgeError, match="boom"):
        next(it)
    assert it.exhausted

    quiet = LazyIter(bad(), errors="stop")
    assert next(quiet) == 1
    with pytest.raises(StopIteration):
        next(quiet)

    with pytest.raises(IterBridgeError, match="not iterable"):
        LazyIter(42)


def test_whisper_side_round_trip():
    boxed = LazyIter([1, 2, 3], box=True)
    values = boxed.collect()
    assert values == [1, 2, 3]  # v1 to_whisper representation round-trips
    assert list(from_whisper_iter(boxed)) == []  # already exhausted, stays lazy-safe
    # Python side pulls native values back out of the bridge.
    assert list(from_whisper_iter([Int(1), Int(2), Str("x")])) == [1, 2, "x"]
    assert list(from_whisper_iter(WList((Int(5), Int(6))))) == [5, 6]
    assert list(from_whisper_iter(lambda: [Int(9)])) == [9]  # callable source
    lazy = LazyIter([Int(1), Int(2)])
    assert list(from_whisper_iter(lazy)) == [1, 2]
    with pytest.raises(IterBridgeError):
        list(from_whisper_iter(42))


def test_exhaustion_semantics():
    it = LazyIter([1])
    assert next(it) == 1
    with pytest.raises(StopIteration):
        next(it)
    with pytest.raises(StopIteration):
        next(it)  # stays exhausted
    assert it.exhausted and it.collect() == []


if __name__ == "__main__":
    rc = pytest.main([__file__, "-v"])
    if rc == 0:
        print("PASS: no-prefetch laziness, combinators, close propagation, Whisper conversion")
        print("WHISP-402 PASS: Python iterator/generator <-> Whisper lazy iterator bridge")
    raise SystemExit(rc)
