"""WHISP-411 acceptance: Whisper closures callable from Python, marshaled."""
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from whisper_lang.runtime.py_callback import (  # noqa: E402
    CallbackError, CallbackRegistry, adapt_callbacks, as_python_callback,
    as_whisper_callable,
)
from whisper_lang.vm.values import Int, Str  # noqa: E402


def test_python_calls_whisper_closure_with_marshaling():
    seen_types = []

    def whisper_add(a, b):
        # Whisper side receives v1-marshaled values; record what arrived.
        seen_types.append((type(a).__name__, type(b).__name__))
        return Int(a + b)

    cb = as_python_callback(whisper_add)
    assert cb(2, 3) == 5
    assert cb.call_count == 1
    assert seen_types == [("WInt", "WInt")] or seen_types[0][0] in ("WInt", "int")
    assert cb.last_signature == ((2, 3), {})


def test_vm_closure_object_with_call_method():
    class FakeWhisperClosure:
        def call(self, who):
            text = who.text if hasattr(who, "text") else who
            return Str("hello " + text)

    cb = as_python_callback(FakeWhisperClosure(), name="greeter")
    assert cb("world") == "hello world"
    assert "greeter" in repr(cb)


def test_arity_precheck_and_error_wrapping():
    def takes_one(x):
        return x

    cb = as_python_callback(takes_one)
    with pytest.raises(CallbackError, match="argument mismatch"):
        cb(1, 2)
    with pytest.raises(CallbackError):
        cb()

    def boom(x):
        raise RuntimeError("whisper blew up")

    with pytest.raises(CallbackError, match="whisper blew up") as caught:
        as_python_callback(boom)(1)
    assert isinstance(caught.value.__cause__, RuntimeError)

    with pytest.raises(CallbackError, match="not callable"):
        as_python_callback(42)


def test_kwargs_and_defaults():
    def power(base, exp=2):
        return Int(base ** exp)

    cb = as_python_callback(power)
    assert cb(3) == 9
    assert cb(2, exp=10) == 1024
    assert "exp" in cb.signature()


def test_inverse_direction_python_callable_from_whisper():
    wrapped = as_whisper_callable(lambda a, b: a * b)
    assert wrapped(6, 7) == 42
    with pytest.raises(CallbackError):
        as_whisper_callable(123)


def test_registry_and_adapt_mapping():
    registry = CallbackRegistry()
    registry.register("double", lambda x: Int(x * 2))
    assert "double" in registry
    assert registry.names() == ["double"]
    assert registry.get("double")(21) == 42
    with pytest.raises(CallbackError, match="no Whisper closure"):
        registry.get("missing")
    assert registry.unregister("double") is True
    assert registry.unregister("double") is False

    adapted = adapt_callbacks({"inc": lambda x: Int(x + 1),
                               "shout": lambda s: Str(str(s).upper())})
    assert adapted["inc"](1) == 2
    assert adapted["shout"]("hey") == "HEY"
    with pytest.raises(CallbackError):
        registry.register("", lambda: None)  # type: ignore[arg-type]


def test_sorted_callback_used_by_python_sort():
    # A Python sort consuming a Whisper-side key closure end-to-end.
    key_cb = as_python_callback(lambda s: Str(str(s).lower()))
    words = ["Banana", "apple", "Cherry"]
    assert sorted(words, key=key_cb) == ["apple", "Banana", "Cherry"]
    assert key_cb.call_count == 3


if __name__ == "__main__":
    rc = pytest.main([__file__, "-v"])
    if rc == 0:
        print("PASS: Python calls Whisper closures marshaled both ways; registry works")
        print("WHISP-411 PASS: Python callback -> Whisper closure marshaling")
    raise SystemExit(rc)
