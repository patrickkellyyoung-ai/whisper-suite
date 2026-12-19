"""WHISP-420 acceptance: py_try/PyImport error-handling edge-case suite."""
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from whisper_lang.runtime.py_marshal import WErr, WOk  # noqa: E402
from whisper_lang.runtime.py_try import (  # noqa: E402
    PyErrorInfo, expect, try_call, try_import, try_with, unwrap_or,
)
from whisper_lang.runtime.py_policy import ImportPolicy  # noqa: E402
from whisper_lang.runtime.py_missing_diag import MissingPackageError  # noqa: E402

FAKE = "definitely_missing_whisp420_pkg"


def test_try_call_success_and_kwargs():
    result = try_call(lambda a, b=2: a + b, 3, b=4)
    assert isinstance(result, WOk) and result.value == 7 and result.is_ok
    assert expect(result) == 7
    assert unwrap_or(result, -1) == 7


def test_try_call_exception_becomes_value():
    def boom():
        raise ValueError("bad value 42")

    result = try_call(boom)
    assert isinstance(result, WErr) and result.is_err
    info = result.error
    assert isinstance(info, PyErrorInfo)
    assert info.type_name == "ValueError" and "bad value 42" in info.message
    assert unwrap_or(result, "fallback") == "fallback"
    with pytest.raises(RuntimeError, match="ValueError") as caught:
        expect(result)
    assert isinstance(caught.value.__cause__, ValueError)  # chained original


def test_try_call_arity_and_type_errors_captured():
    result = try_call(lambda a, b: a + b, 1)  # missing arg
    assert result.is_err and result.error.type_name == "TypeError"
    not_callable = try_call(42)
    assert not_callable.is_err and "not callable" in not_callable.error.message


def test_try_call_base_exceptions_not_caught_by_default():
    def interrupt():
        raise KeyboardInterrupt()

    with pytest.raises(KeyboardInterrupt):
        try_call(interrupt)
    caught = try_call(interrupt, catch=(KeyboardInterrupt,))
    assert caught.is_err and caught.error.type_name == "KeyboardInterrupt"


def test_try_call_selective_catch_propagates():
    def raiser():
        raise KeyError("nope")

    with pytest.raises(KeyError):
        try_call(raiser, catch=(ValueError,))


def test_try_import_success_and_missing():
    ok = try_import("json")
    assert ok.is_ok and ok.value.dumps({"a": 1}) == '{"a": 1}'
    missing = try_import(FAKE)
    assert missing.is_err
    assert missing.error.type_name == "MissingPackageError"
    assert f"whisper pkg py-add {FAKE}" in (missing.error.remedy or
                                            missing.error.message)


def test_try_import_policy_blocked():
    policy = ImportPolicy.allowlist("json")
    blocked = try_import("os", policy=policy)
    assert blocked.is_err
    assert blocked.error.type_name == "ImportBlockedError"
    assert "os" in blocked.error.message
    allowed = try_import("json", policy=policy)
    assert allowed.is_ok


class _Recorder:
    def __init__(self, events, suppress=False, fail_enter=False):
        self.events, self.suppress, self.fail_enter = events, suppress, fail_enter

    def __enter__(self):
        if self.fail_enter:
            raise RuntimeError("enter failed")
        self.events.append("enter")
        return "resource"

    def __exit__(self, exc_type, exc, tb):
        self.events.append(f"exit:{exc_type.__name__ if exc_type else 'ok'}")
        return self.suppress


def test_try_with_success_and_body_error():
    events = []
    result = try_with(_Recorder(events), lambda v: v.upper())
    assert result.is_ok and result.value == "RESOURCE"
    assert events == ["enter", "exit:ok"]

    events2 = []
    def bad(value):
        raise ValueError("body blew up")
    failed = try_with(_Recorder(events2), bad)
    assert failed.is_err and failed.error.type_name == "ValueError"
    assert events2 == ["enter", "exit:ValueError"]


def test_try_with_suppression_and_enter_failure():
    events = []
    def bad(value):
        raise RuntimeError("swallow me")
    suppressed = try_with(_Recorder(events, suppress=True), bad)
    assert suppressed.is_ok and suppressed.value is None

    enter_failed = try_with(_Recorder([], fail_enter=True), lambda v: v)
    assert enter_failed.is_err and "enter failed" in enter_failed.error.message

    not_cm = try_with(42, lambda v: v)
    assert not_cm.is_err and "not a context manager" in not_cm.error.message


def test_expect_rejects_non_results():
    with pytest.raises(TypeError):
        expect("not a result")  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        expect(WErr("raw-error"))  # type: ignore[arg-type]


def test_nested_try_call_and_callback_error():
    # A WhisperClosureAdapter raising becomes a py_try WErr, not a crash.
    from whisper_lang.runtime.py_callback import as_python_callback

    def whisper_boom(x):
        raise RuntimeError("closure exploded")

    cb = as_python_callback(whisper_boom)
    result = try_call(cb, 1)
    assert result.is_err and result.error.type_name == "CallbackError"
    assert "closure exploded" in result.error.message


if __name__ == "__main__":
    rc = pytest.main([__file__, "-v"])
    if rc == 0:
        print("PASS: py_try turns failures into values; imports/with/callbacks covered")
        print("WHISP-420 PASS: PyImport error-handling & `py_try` edge-case suite")
    raise SystemExit(rc)
