"""WHISP-223 acceptance: generators and lazy adapters stream 100k items with .filter().map().take()."""
import sys
import time
import tracemalloc
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from whisper_lang.vm import values as V  # noqa: E402
from whisper_lang.vm.iterators_v2 import (  # noqa: E402
    MAX_CHAIN_DEPTH, IteratorError, Lazy, count_from, empty, from_wlist, generator, iterate, lazy, lazy_range, once, repeat)


def counted(n=None):
    """A source that records exactly how many items were pulled from it."""
    pulled = {"n": 0}

    def gen():
        i = 0
        while n is None or i < n:
            pulled["n"] += 1
            yield i
            i += 1

    return lazy(gen()), pulled


# ---------------------------------------------------------------------------------------------- the acceptance
def test_streams_100k_items_through_filter_map_take():
    src, pulled = counted()                       # an INFINITE source
    out = src.filter(lambda x: x % 3 == 0).map(lambda x: x * 2).take(100_000).collect()
    ref = [x * 2 for x in range(0, 300_000, 3)]
    assert out == ref and len(out) == 100_000
    assert pulled["n"] == 299_998, pulled      # the 100,000th multiple of 3 is 299,997 -> items 0..299,997 pulled, none beyond


def test_the_stream_never_materialises_an_intermediate_list():
    tracemalloc.start()
    count = lazy_range(0, 2_000_000).filter(lambda x: x % 2 == 0).map(lambda x: x + 1).take(500_000).count()
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    assert count == 500_000
    assert peak < 200_000, f"peak {peak} bytes: the pipeline is holding items instead of streaming them"
    tracemalloc.start()
    held = list(range(500_000))
    _, peak_list = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    assert peak_list > 20 * peak and len(held) == 500_000      # control: a materialised list is orders of magnitude bigger


def test_throughput_is_reasonable():
    t0 = time.perf_counter()
    assert count_from().filter(lambda x: x & 1).map(lambda x: x * x).take(100_000).sum() == sum((2 * i + 1) ** 2 for i in range(100_000))
    assert time.perf_counter() - t0 < 3.0


# ---------------------------------------------------------------------------------------------- laziness
def test_building_a_pipeline_runs_nothing():
    log = []
    src, pulled = counted(10)
    pipeline = (src.map(lambda x: log.append(("map", x)) or x).filter(lambda x: log.append(("filter", x)) or True)
                .inspect(lambda x: log.append(("inspect", x))).take(5).enumerate().skip(1))
    assert log == [] and pulled["n"] == 0
    assert isinstance(pipeline, Lazy)


def test_items_flow_one_at_a_time_through_every_stage():
    log = []
    src, _ = counted(3)
    src.map(lambda x: log.append(f"map{x}") or x).filter(lambda x: log.append(f"filter{x}") or True).for_each(lambda x: log.append(f"each{x}"))
    assert log == ["map0", "filter0", "each0", "map1", "filter1", "each1", "map2", "filter2", "each2"]


def test_take_pulls_exactly_n_and_take_zero_pulls_nothing():
    src, pulled = counted()
    assert src.take(5).collect() == [0, 1, 2, 3, 4] and pulled["n"] == 5
    src, pulled = counted()
    assert src.take(0).collect() == [] and pulled["n"] == 0
    src, pulled = counted()
    assert src.filter(lambda x: x % 10 == 9).take(3).collect() == [9, 19, 29] and pulled["n"] == 30


def test_early_exit_terminals_stop_pulling():
    for op, expect_pulled in ((lambda s: s.first(), 1), (lambda s: s.nth(4), 5), (lambda s: s.find(lambda x: x == 6), 7),
                              (lambda s: s.any(lambda x: x == 3), 4), (lambda s: s.all(lambda x: x < 2), 3)):
        src, pulled = counted()
        op(src)
        assert pulled["n"] == expect_pulled


# ---------------------------------------------------------------------------------------------- adapters & terminals
def test_every_adapter_matches_the_obvious_reference():
    xs = list(range(1, 11))
    L = lambda: lazy(xs)  # noqa: E731
    assert L().map(lambda x: x * 2).collect() == [x * 2 for x in xs]
    assert L().filter(lambda x: x % 2).collect() == [1, 3, 5, 7, 9]
    assert L().take(3).collect() == [1, 2, 3] and L().skip(8).collect() == [9, 10] and L().skip(99).collect() == []
    assert L().take_while(lambda x: x < 4).collect() == [1, 2, 3]
    assert L().skip_while(lambda x: x < 8).collect() == [8, 9, 10]
    assert L().enumerate().take(2).collect() == [(0, 1), (1, 2)] and L().enumerate(10).first() == (10, 1)
    assert L().step_by(3).collect() == [1, 4, 7, 10] and L().step_by(1).count() == 10
    assert L().chunks(4).collect() == [[1, 2, 3, 4], [5, 6, 7, 8], [9, 10]]
    assert L().zip("abc").collect() == [(1, "a"), (2, "b"), (3, "c")]
    assert L().take(2).chain([100, 200]).collect() == [1, 2, 100, 200]
    assert lazy([1, 2, 3]).flat_map(lambda x: [x] * x).collect() == [1, 2, 2, 3, 3, 3]
    assert lazy([1, 2]).flat_map(lambda x: lazy([x, -x])).collect() == [1, -1, 2, -2]
    seen = []
    assert L().inspect(seen.append).take(2).collect() == [1, 2] and seen == [1, 2]


def test_every_terminal_matches_the_obvious_reference():
    xs = [5, 3, 9, 1]
    L = lambda: lazy(xs)  # noqa: E731
    assert L().sum() == 18 and L().sum(100) == 118 and lazy([]).sum() == 0
    assert L().fold("", lambda a, x: a + str(x)) == "5391"
    assert L().count() == 4 and lazy([]).count() == 0
    assert L().first() == 5 and lazy([]).first("d") == "d" and L().last() == 1 and lazy([]).last("d") == "d"
    assert L().nth(2) == 9 and L().nth(9, "none") == "none"
    assert L().min() == 1 and L().max() == 9 and L().max(key=lambda x: -x) == 1 and lazy([]).min(default="e") == "e"
    assert L().any(lambda x: x > 8) and not L().any(lambda x: x > 9) and L().all(lambda x: x > 0) and lazy([]).all(lambda x: False)
    assert L().find(lambda x: x < 4) == 3 and L().find(lambda x: x > 99, "no") == "no"


def test_constructors_and_infinite_sources():
    assert count_from(5, 5).take(3).collect() == [5, 10, 15]
    assert repeat("x", 3).collect() == ["x"] * 3 and repeat(7).take(4).collect() == [7] * 4
    assert iterate(lambda x: x * 2, 1).take(6).collect() == [1, 2, 4, 8, 16, 32]
    assert lazy_range(3).take(2).collect() == [0, 1, 2][:2] and lazy_range(10, 0, -3).collect() == [10, 7, 4, 1]
    assert empty().collect() == [] and once(9).collect() == [9]
    assert lazy("abc").collect() == ["a", "b", "c"] and lazy({"k": 1}).collect() == ["k"]


# ---------------------------------------------------------------------------------------------- generators (`yield`)
def test_generator_body_runs_only_on_demand():
    log = []

    @generator
    def evens(limit):
        log.append("started")
        n = 0
        while n < limit:
            yield n
            log.append(f"resumed after {n}")
            n += 2

    g = evens(6)
    assert log == []                                   # calling a generator runs nothing
    assert g.first() == 0 and log == ["started"]       # first() pulled one item and stopped
    assert evens(6).collect() == [0, 2, 4]


def test_generators_are_independent_infinite_and_composable():
    @generator
    def fib():
        a, b = 0, 1
        while True:
            yield a
            a, b = b, a + b

    assert fib().take(10).collect() == [0, 1, 1, 2, 3, 5, 8, 13, 21, 34]
    assert fib().filter(lambda x: x % 2 == 0).take(5).collect() == [0, 2, 8, 34, 144]
    a, b = fib(), fib()
    assert a.first() == 0 and b.take(3).collect() == [0, 1, 1]       # separate state per call

    @generator
    def nothing():
        return
        yield

    assert nothing().collect() == []


def test_a_function_without_yield_is_not_a_generator():
    with pytest.raises(IteratorError) as ei:
        generator(lambda: 1)
    assert ei.value.code == "E_NOT_GENERATOR"


# ---------------------------------------------------------------------------------------------- deterministic cleanup
def make_resource():
    events = []

    @generator
    def reader():
        events.append("open")
        try:
            i = 0
            while True:
                yield i
                i += 1
        finally:
            events.append("closed")

    return reader, events


def test_take_closes_the_generator_it_drained():
    reader, events = make_resource()
    assert reader().map(lambda x: x + 1).take(3).collect() == [1, 2, 3]
    assert events == ["open", "closed"]


def test_early_exit_terminals_close_their_sources():
    for op in (lambda s: s.first(), lambda s: s.find(lambda x: x == 2), lambda s: s.any(lambda x: x == 1), lambda s: s.nth(3)):
        reader, events = make_resource()
        op(reader())
        assert events == ["open", "closed"]


def test_an_exception_in_a_user_function_still_runs_cleanup_and_propagates():
    reader, events = make_resource()

    def boom(x):
        if x == 2:
            raise ZeroDivisionError("bad item")
        return x

    with pytest.raises(ZeroDivisionError):
        reader().map(boom).collect()
    assert events == ["open", "closed"]


def test_explicit_close_and_with_blocks_run_cleanup_once():
    reader, events = make_resource()
    it = reader().map(lambda x: x)
    assert next(it) == 0
    it.close()
    it.close()                                        # idempotent
    assert events == ["open", "closed"]
    reader2, events2 = make_resource()
    with reader2().filter(lambda x: True) as chain:
        next(chain)
    assert events2 == ["open", "closed"]


def test_closing_a_chain_closes_every_generator_in_it():
    r1, e1 = make_resource()
    r2, e2 = make_resource()
    zipped = r1().zip(r2()).chain(r1())
    next(zipped)
    zipped.close()
    assert e1.count("closed") >= 1 and e2 == ["open", "closed"]


# ---------------------------------------------------------------------------------------------- ownership
def test_a_source_moved_into_an_adapter_cannot_be_used_again():
    src = lazy([1, 2, 3])
    mapped = src.map(lambda x: x)
    for use in (lambda: next(src), lambda: src.collect(), lambda: src.map(lambda x: x), lambda: src.take(1)):
        with pytest.raises(IteratorError) as ei:
            use()
        assert ei.value.code == "E_ITER_MOVED"
    assert mapped.collect() == [1, 2, 3]


def test_terminals_consume_an_iterator_exactly_once():
    it = lazy([1, 2, 3])
    assert it.collect() == [1, 2, 3]
    with pytest.raises(IteratorError) as ei:
        it.collect()
    assert ei.value.code == "E_ITER_MOVED"
    with pytest.raises(IteratorError):
        it.count()


def test_a_for_loop_can_drain_an_iterator_without_moving_it():
    it = lazy([1, 2, 3])
    assert [x for x in it] == [1, 2, 3] and [x for x in it] == []      # natural exhaustion is not an error


# ---------------------------------------------------------------------------------------------- validation & limits
def test_bad_arguments_are_rejected_with_codes():
    src = lambda: lazy([1, 2, 3])  # noqa: E731
    cases = [lambda: src().map(5), lambda: src().filter(None), lambda: src().take(-1), lambda: src().take(True), lambda: src().take(1.5),
             lambda: src().skip(-2), lambda: src().step_by(0), lambda: src().chunks(0), lambda: src().chunks("2"),
             lambda: src().for_each("x"), lambda: src().fold(0, None), lambda: src().zip(5), lambda: src().chain(None),
             lambda: lazy(7), lambda: lazy_range(0, 5, 0), lambda: repeat(1, -1), lambda: iterate(3, 1), lambda: src().nth(-1),
             lambda: from_wlist([1, 2])]
    for bad in cases:
        with pytest.raises(IteratorError) as ei:
            bad()
        assert ei.value.code == "E_ITER_ARG"


def test_pathologically_deep_chains_are_refused_cleanly():
    it = lazy([1])
    for _ in range(MAX_CHAIN_DEPTH):
        it = it.map(lambda x: x)
    assert it.collect() == [1]                                         # the maximum depth really works (no RecursionError)
    deep = lazy([1])
    with pytest.raises(IteratorError) as ei:
        for _ in range(MAX_CHAIN_DEPTH + 5):
            deep = deep.map(lambda x: x)
    assert ei.value.code == "E_ITER_DEPTH"


def test_whisper_list_values_round_trip():
    wl = V.wlist([V.Int(1), V.Int(2), V.Int(3), V.Int(4)])
    out = from_wlist(wl).filter(lambda v: v.n % 2 == 0).map(lambda v: V.Int(v.n * 10)).collect_wlist()
    assert out == V.wlist([V.Int(20), V.Int(40)]) and out.format() == "[20, 40]"


if __name__ == "__main__":
    rc = pytest.main([__file__, "-q"])
    if rc == 0:
        print("PASS: 100k items stream lazily through filter/map/take; deterministic cleanup; move semantics")
        print("WHISP-223 PASS: generators and lazy iterators")
    raise SystemExit(rc)
