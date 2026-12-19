"""WHISP-206 acceptance: the postfix `?` operator - happy-path unwrapping and early Err/None return."""
import sys
import threading
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from whisper_lang.vm import values as V  # noqa: E402
from whisper_lang.vm.errors import format_runtime_error  # noqa: E402
from whisper_lang.vm.try_operator import (  # noqa: E402
    NONE, TryContext, TryEarlyReturn, TryError, TryKind, call_with_try, err, ok, some, try_function, try_op)

R, O = TryKind.RESULT, TryKind.OPTION


def parse_int(text):
    s = text.text
    return ok(V.Int(int(s))) if s.lstrip("-").isdigit() else err(V.Str(f"not a number: {s}"))


# ----------------------------------------------------------------------------------------- happy path
def test_ok_and_some_unwrap_to_the_inner_value_and_execution_continues():
    @try_function(R)
    def add(t, a, b):
        x = t(parse_int(a))
        y = t(parse_int(b))
        return ok(V.Int(x.n + y.n))

    assert add(V.Str("40"), V.Str("2")) == ok(V.Int(42))

    @try_function(O)
    def first_plus_one(t, items):
        head = t(some(items.items[0]) if items.items else NONE)
        return some(V.Int(head.n + 1))

    assert first_plus_one(V.wlist([V.Int(9), V.Int(1)])) == some(V.Int(10))


def test_unwrapping_returns_the_very_same_value_object():
    inner = V.wlist([V.Int(1), V.Str("x")])
    ctx = TryContext(R, "f")
    assert try_op(ok(inner), ctx) is inner
    assert try_op(some(inner), TryContext(O, "g")) is inner


def test_ok_wrapping_an_error_value_is_still_ok_no_double_unwrapping():
    ctx = TryContext(R, "f")
    nested = ok(err(V.Str("inner failure")))
    assert try_op(nested, ctx) == err(V.Str("inner failure"))             # unwrapped ONE level, no early return
    octx = TryContext(O, "g")
    assert try_op(some(NONE), octx) == NONE                               # some(none)? -> none, execution continues


# ----------------------------------------------------------------------------------------- early return
def test_err_returns_early_with_the_identical_error_and_skips_the_rest_of_the_body():
    log = []
    bad = err(V.Str("boom"))

    @try_function(R)
    def f(t):
        log.append("before")
        t(bad)
        log.append("after")          # must never run
        return ok(V.Int(1))

    result = f()
    assert result is bad and log == ["before"]


def test_none_returns_early_and_skips_the_rest():
    log = []

    @try_function(O)
    def f(t):
        t(some(V.Int(1)))
        log.append("a")
        t(NONE)
        log.append("b")
        return some(V.Int(2))

    assert f() is NONE and log == ["a"]


def test_a_loop_short_circuits_at_the_first_failure():
    parsed = []

    @try_function(R)
    def total(t, items):
        acc = 0
        for item in items:
            parsed.append(item.text)
            acc += t(parse_int(item)).n
        return ok(V.Int(acc))

    assert total([V.Str("1"), V.Str("2"), V.Str("3")]) == ok(V.Int(6))
    parsed.clear()
    assert total([V.Str("1"), V.Str("x"), V.Str("3"), V.Str("4")]) == err(V.Str("not a number: x"))
    assert parsed == ["1", "x"], "items after the failure must not be processed"


def test_early_return_ends_only_the_function_it_happened_in():
    log = []

    @try_function(R)
    def inner(t):
        t(err(V.Str("inner failed")))
        return ok(V.Int(0))

    @try_function(R)
    def outer(t):
        got = inner()                       # inner early-returns; outer keeps going
        log.append(("outer saw", got))
        recovered = ok(V.Int(7)) if not got.ok else got
        return recovered

    assert outer() == ok(V.Int(7)) and log == [("outer saw", err(V.Str("inner failed")))]


def test_errors_propagate_through_many_layers_with_one_question_mark_each():
    @try_function(R)
    def leaf(t, n):
        return err(V.Str("deep")) if n == 0 else ok(V.Int(n))

    def make(layer_below):
        @try_function(R)
        def layer(t, n):
            return ok(V.Int(t(layer_below(n)).n + 1))
        return layer

    f = leaf
    for _ in range(150):
        f = make(f)
    assert f(0) == err(V.Str("deep"))
    assert f(1) == ok(V.Int(151))


# ----------------------------------------------------------------------------------------- error conversion
def test_convert_error_applies_only_on_the_early_return_path():
    calls = []

    def to_app(e):
        calls.append(e)
        return V.Struct("AppError", (("cause", e),))

    @try_function(R, convert_error=to_app)
    def f(t, r):
        t(r)
        return ok(V.Int(1))

    assert f(ok(V.Int(5))) == ok(V.Int(1)) and calls == []
    assert f(err(V.Str("disk"))) == err(V.Struct("AppError", (("cause", V.Str("disk")),)))
    assert calls == [V.Str("disk")]


def test_bad_converters_are_reported_not_ignored():
    def returns_python_string(e):
        return "not a value"

    def raises(e):
        raise RuntimeError("converter bug")

    for conv, needle in ((returns_python_string, "must return a Whisper value"), (raises, "RuntimeError: converter bug")):
        ctx = TryContext(R, "f", convert_error=conv)
        with pytest.raises(TryError) as ei:
            try_op(err(V.Str("x")), ctx, line=9)
        assert ei.value.kind == "TryConvertFailed" and needle in ei.value.message and ei.value.frames[0].line == 9


# ----------------------------------------------------------------------------------------- misuse is a typed error
def test_result_and_option_are_never_silently_mixed():
    with pytest.raises(TryError) as ei:
        try_op(err(V.Str("e")), TryContext(O, "opt_fn", "m.wh"), line=3)
    assert ei.value.kind == "TryContextMismatch" and "opt_fn" in ei.value.message
    assert (ei.value.frames[0].file, ei.value.frames[0].line, ei.value.frames[0].func) == ("m.wh", 3, "opt_fn")
    with pytest.raises(TryError) as ei:
        try_op(NONE, TryContext(R, "res_fn"))
    assert ei.value.kind == "TryContextMismatch"
    with pytest.raises(TryError):
        try_op(ok(V.Int(1)), TryContext(O, "opt_fn"))      # even a SUCCESSFUL Result is rejected in an Option function


def test_values_that_are_not_result_or_option_are_rejected():
    ctx = TryContext(R, "f")
    for bad in (V.Int(1), V.Float(1.5), V.Bool(True), V.Str("s"), V.wlist([]), V.wmap([]), V.Struct("P", ()), V.Enum("E", "A"),
                V.PyObject("x", 1), None, 7, "text", (1, 2), [ok(V.Int(1))]):
        with pytest.raises(TryError) as ei:
            try_op(bad, ctx)
        assert ei.value.kind == "TryNotTryable", bad


def test_the_operator_outside_a_function_is_an_error():
    with pytest.raises(TryError) as ei:
        try_op(ok(V.Int(1)), None, line=4)
    assert ei.value.kind == "TryOutsideFunction" and ei.value.frames[0].func == "<module>"


def test_functions_must_return_their_declared_family():
    @try_function(R)
    def returns_option(t):
        return some(V.Int(1))

    @try_function(O)
    def returns_int(t):
        return V.Int(3)

    @try_function(R)
    def returns_python_none(t):
        return None

    for fn in (returns_option, returns_int, returns_python_none):
        with pytest.raises(TryError) as ei:
            fn()
        assert ei.value.kind == "TryReturnKindMismatch"


def test_errors_render_with_a_wh_stack_trace():
    with pytest.raises(TryError) as ei:
        try_op(V.Int(1), TryContext(R, "load", "app.wh"), line=12)
    text = format_runtime_error(ei.value)
    assert 'File "app.wh", line 12, in load' in text and "TryNotTryable" in text


# ----------------------------------------------------------------------------------------- the signal itself
def test_a_broad_except_exception_cannot_swallow_the_early_return():
    @try_function(R)
    def f(t):
        try:
            t(err(V.Str("x")))
        except Exception:                     # user/stdlib code with a catch-all must not break `?`
            return ok(V.Int(999))
        return ok(V.Int(1))

    assert f() == err(V.Str("x"))
    assert not issubclass(TryEarlyReturn, Exception) and issubclass(TryEarlyReturn, BaseException)


def test_ordinary_exceptions_are_not_mistaken_for_early_returns():
    @try_function(R)
    def f(t):
        raise KeyError("a real bug")

    with pytest.raises(KeyError):
        f()

    @try_function(R)
    def g(t):
        raise KeyboardInterrupt()

    with pytest.raises(KeyboardInterrupt):
        g()


def test_the_signal_never_escapes_a_function_boundary():
    def helper_deep_in_the_call_stack(t):
        t(err(V.Str("from a helper")))      # raised in a plain Python helper called by the body

    @try_function(R)
    def f(t):
        helper_deep_in_the_call_stack(t)
        return ok(V.Int(0))

    assert f() == err(V.Str("from a helper"))


def test_inputs_are_never_mutated():
    e = err(V.Str("same"))
    before = (e, V.whash(e), e.format())
    ctx = TryContext(R, "f", convert_error=lambda x: V.Struct("W", (("e", x),)))
    with pytest.raises(TryEarlyReturn):
        try_op(e, ctx)
    assert (e, V.whash(e), e.format()) == before


def test_concurrent_calls_do_not_share_state():
    @try_function(R)
    def f(t, n):
        t(ok(V.Int(n)) if n % 2 == 0 else err(V.Int(n)))
        return ok(V.Int(n * 10))

    results, errors = {}, []

    def worker(i):
        try:
            for k in range(200):
                n = i * 1000 + k
                results[n] = f(n)
        except BaseException as exc:  # noqa: BLE001
            errors.append(exc)

    threads = [threading.Thread(target=worker, args=(i,)) for i in range(8)]
    [t.start() for t in threads]
    [t.join(60) for t in threads]
    assert not errors and len(results) == 1600
    assert all((r == ok(V.Int(n * 10))) if n % 2 == 0 else (r == err(V.Int(n))) for n, r in results.items())


def test_call_with_try_without_the_decorator_matches_it():
    ctx = TryContext(O, "manual")
    assert call_with_try(ctx, lambda t, x: some(V.Int(t(x).n + 1)), some(V.Int(1))) == some(V.Int(2))
    assert call_with_try(ctx, lambda t, x: some(V.Int(t(x).n + 1)), NONE) is NONE


if __name__ == "__main__":
    rc = pytest.main([__file__, "-q"])
    if rc == 0:
        print("PASS: ? unwraps Ok/Some, early-returns the identical Err/None, rejects every misuse with a typed error")
        print("WHISP-206 PASS: error propagation operator")
    raise SystemExit(rc)
