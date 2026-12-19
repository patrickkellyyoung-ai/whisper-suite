"""WHISP2-108-R2: Python <-> .wh FFI roundtrip types & errors test suite."""
from __future__ import annotations

import hashlib
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from whisper_lang.swarm_sdk.wh_py_ffi import (  # noqa: E402
    FFIError,
    MAX_SOURCE_BYTES,
    WhisperFFI,
    WhisperModule,
)

TOKEN = "WHISP2-108-R2_OK"

FULL_SOURCE = '''struct Pair {
    left: int,
    right: int,
}

fn add(a: int, b: int) -> int:
    return a + b

fn types(a, b):
    return [a, b, true, false, none]

fn echo(x):
    return x

fn pair(a: int, b: int):
    return Pair { left: a, right: b }

fn maybe(flag: bool):
    if flag:
        return Ok(7)
    return Err("no")

fn return_dict(key: str, value: int):
    let out = {}
    out[key] = value
    return out

fn sum_list(xs):
    let total = 0
    for x in xs:
        total = total + x
    return total

fn greet(name: str, prefix: str) -> str:
    return prefix + " " + name

fn boom():
    raise ValueError("exploded")

fn fail():
    return missing_name

fn _private():
    return 1
'''


@pytest.fixture()
def ffi():
    return WhisperFFI()


@pytest.fixture(scope="module")
def module():
    return WhisperFFI().load_source(FULL_SOURCE, source_path="ffi_roundtrip.wh")


# ------------------------------------------------------------------- types ---
def test_primitives_and_containers_roundtrip(module):
    assert module.call("add", 7, 9) == 16
    assert module.call("add", -3, 3) == 0
    assert module.call("types", 1, "x") == [1, "x", True, False, None]
    assert module.call("types", 2.5, [1, 2]) == [2.5, [1, 2], True, False, None]
    assert module.call("types", {"k": "v"}, True) == [
        {"k": "v"}, True, True, False, None]
    payload = [1, [2, 3], {"a": [True, None]}, "text", 4.5]
    assert module.call("echo", payload) == payload
    assert module.call("echo", None) is None
    assert module.call("echo", True) is True
    assert module.call("echo", 3.25) == 3.25
    assert module.call("sum_list", [1, 2, 3, 4]) == 10
    assert module.call("sum_list", []) == 0
    assert module.call("return_dict", "answer", 42) == {"answer": 42}


def test_kwargs_and_mixed_calls(module):
    assert module.call("add", a=3, b=4) == 7
    assert module.call("add", 5, b=6) == 11
    assert module.call("greet", name="swarm", prefix="hi") == "hi swarm"
    assert module.call("greet", "swarm", prefix="yo") == "yo swarm"
    with pytest.raises(FFIError) as exc:
        module.call("add", 1, 2, 3)
    assert exc.value.code == "whisper_runtime"
    assert exc.value.__cause__ is not None


def test_struct_result_and_option_roundtrip(module):
    point = module.call("pair", 4, 5)
    assert type(point).__name__ == "Pair"
    assert point.left == 4 and point.right == 5
    ok = module.call("maybe", True)
    err = module.call("maybe", False)
    assert ok.is_ok() is True and ok.unwrap() == 7
    assert err.is_err() is True
    with pytest.raises(Exception):
        err.unwrap()


def test_functions_list_is_sorted_public_callables(module):
    functions = module.functions()
    assert functions == tuple(sorted(functions))
    for expected in ("Pair", "add", "boom", "echo", "fail", "greet", "maybe",
                     "pair", "return_dict", "sum_list", "types"):
        assert expected in functions
    assert "_private" not in functions
    assert "_make_struct_class" not in functions
    assert "WhisperList" not in functions
    assert "json" not in functions
    for name in ("", "__name__", "Ok"):
        assert name not in functions


# ----------------------------------------------------------------- errors ----
def test_error_hierarchy_attributes_and_message():
    error = FFIError("some_code", "some message")
    assert isinstance(error, RuntimeError)
    assert error.code == "some_code"
    assert error.message == "some message"
    assert str(error) == "some message"


def test_compile_and_runtime_errors_are_typed_with_causes(module):
    ffi = WhisperFFI()
    with pytest.raises(FFIError) as compile_err:
        ffi.load_source("fn broken(:\n")
    assert compile_err.value.code == "compile_error"
    assert compile_err.value.message
    with pytest.raises(FFIError) as runtime_err:
        module.call("fail")
    assert runtime_err.value.code == "whisper_runtime"
    assert "NameError" in runtime_err.value.message
    assert isinstance(runtime_err.value.__cause__, NameError)
    with pytest.raises(FFIError) as raised_err:
        module.call("boom")
    assert raised_err.value.code == "whisper_runtime"
    assert "ValueError: exploded" in raised_err.value.message
    assert isinstance(raised_err.value.__cause__, ValueError)


def test_missing_invalid_functions_and_invalid_module(module, ffi):
    with pytest.raises(FFIError) as missing:
        module.call("absent")
    assert missing.value.code == "function_not_found"
    with pytest.raises(FFIError) as runtime_name:
        module.call("missing_name")
    assert runtime_name.value.code == "function_not_found"
    for bad in ("", None, 123):
        with pytest.raises(FFIError) as invalid:
            module.call(bad)
        assert invalid.value.code == "invalid_function"
    # whitespace is a non-empty string name; lookup simply misses
    with pytest.raises(FFIError) as whitespace:
        module.call("   ")
    assert whitespace.value.code == "function_not_found"
    for bad_module in (None, {}, "module", object()):
        with pytest.raises(FFIError) as invalid_mod:
            ffi.call(bad_module, "add", 1, 2)
        assert invalid_mod.value.code == "invalid_module"


def test_load_source_validation_and_size_boundary(ffi):
    for source, code in ((None, "invalid_source"), (5, "invalid_source"),
                         (b"fn f(): return 1", "invalid_source"),
                         ("", "empty_source"), ("   \n\t ", "empty_source")):
        with pytest.raises(FFIError) as error:
            ffi.load_source(source)
        assert error.value.code == code
    too_big = "fn one():\n    return 1\n" + "x" * MAX_SOURCE_BYTES
    with pytest.raises(FFIError) as error:
        ffi.load_source(too_big)
    assert error.value.code == "source_too_large"
    base = "fn one():\n    return 1\n"
    pad = MAX_SOURCE_BYTES - len(base.encode("utf-8"))
    body = base + "# " + "x" * (pad - 3) + "\n"
    assert len(body.encode("utf-8")) == MAX_SOURCE_BYTES
    module = ffi.load_source(body, source_path="boundary.wh")
    assert module.call("one") == 1


# ------------------------------------------------------------------ cache ----
def test_cache_identity_digest_and_path_sensitivity():
    ffi = WhisperFFI()
    source = "fn inc(n):\n    return n + 1\n"
    first = ffi.load_source(source, source_path="a.wh")
    second = ffi.load_source(source, source_path="a.wh")
    assert first is second
    expected_digest = hashlib.sha256(
        source.encode("utf-8") + b"\0" + b"a.wh"
    ).hexdigest()
    assert first.digest == expected_digest
    assert len(first.digest) == 64
    other_path = ffi.load_source(source, source_path="b.wh")
    assert other_path is not first
    assert other_path.digest != first.digest
    changed = ffi.load_source("fn inc(n):\n    return n + 2\n", source_path="a.wh")
    assert changed is not first
    assert changed.call("inc", 1) == 3
    assert first.call("inc", 1) == 2
    assert len(ffi) == 3
    dot = ffi.load_source("fn zero():\n    return 0\n", source_path=".")
    default = ffi.load_source("fn zero():\n    return 0\n")
    assert dot is default
    assert dot.source_path == Path("<python-ffi>.wh")


def test_lru_eviction_touch_and_clear():
    ffi = WhisperFFI(max_modules=2)
    a = ffi.load_source("fn a():\n    return 'a'\n")
    b = ffi.load_source("fn b():\n    return 'b'\n")
    assert len(ffi) == 2
    assert ffi.load_source("fn a():\n    return 'a'\n") is a  # touch A
    c = ffi.load_source("fn c():\n    return 'c'\n")
    assert len(ffi) == 2
    assert ffi.load_source("fn a():\n    return 'a'\n") is a  # c now least-recent
    assert ffi.load_source("fn b():\n    return 'b'\n") is not b  # evicted -> reload; evicts c
    assert ffi.load_source("fn a():\n    return 'a'\n") is a
    assert ffi.load_source("fn c():\n    return 'c'\n") is not c  # evicted -> reload; evicts b
    ffi.clear()
    assert len(ffi) == 0
    assert ffi.load_source("fn c():\n    return 'c'\n") is not c


def test_max_modules_validation_and_default():
    for bad in (0, -1, True, False, 1.5, "2", None):
        with pytest.raises(ValueError):
            WhisperFFI(bad)
    assert WhisperFFI().max_modules == 32
    assert WhisperFFI(1).max_modules == 1


def test_load_source_does_not_run_main():
    ffi = WhisperFFI()
    source = 'fn main():\n    raise ValueError("must not run at load")\n\nfn value():\n    return 5\n'
    module = ffi.load_source(source)
    assert "main" in module.functions()
    assert module.call("value") == 5
    with pytest.raises(FFIError) as error:
        module.call("main")
    assert error.value.code == "whisper_runtime"
    assert "must not run at load" in error.value.message


# ------------------------------------------------------------------ files ----
def test_load_file_real_disk_and_io_errors(tmp_path):
    path = tmp_path / "real_ffi_module.wh"
    path.write_text("fn square(n: int) -> int:\n    return n * n\n", encoding="utf-8")
    ffi = WhisperFFI()
    module = ffi.load_file(path)
    assert isinstance(module, WhisperModule)
    assert module.call("square", 12) == 144
    assert module.source_path == path.resolve()
    assert ffi.load_file(str(path)) is module
    assert len(ffi) == 1

    missing = tmp_path / "does_not_exist.wh"
    with pytest.raises(FFIError) as io_error:
        ffi.load_file(missing)
    assert io_error.value.code == "source_io"

    with pytest.raises(FFIError) as dir_error:
        ffi.load_file(tmp_path)
    assert dir_error.value.code == "source_io"

    binary = tmp_path / "bad_utf8.wh"
    binary.write_bytes(b"fn bad():\n    return \xff\xfe\n")
    with pytest.raises(FFIError) as decode_error:
        ffi.load_file(binary)
    assert decode_error.value.code == "source_io"


def test_file_changes_produce_new_modules(tmp_path):
    path = tmp_path / "changing.wh"
    ffi = WhisperFFI()
    path.write_text("fn version():\n    return 1\n", encoding="utf-8")
    v1 = ffi.load_file(path)
    assert v1.call("version") == 1
    path.write_text("fn version():\n    return 2\n", encoding="utf-8")
    v2 = ffi.load_file(path)
    assert v2 is not v1
    assert v2.call("version") == 2
    assert v1.call("version") == 1
    assert len(ffi) == 2


# ----------------------------------------------------------- concurrency -----
def test_concurrent_calls_and_cached_loads_are_thread_safe():
    ffi = WhisperFFI(max_modules=16)
    source = "fn double(n):\n    return n * 2\nfn tag(s):\n    return 'tag:' + s\n"
    warm = ffi.load_source(source, source_path="concurrent.wh")

    def call_worker(index: int):
        module = ffi.load_source(source, source_path="concurrent.wh")
        assert module is warm
        return ffi.call(module, "double", index), module.call("tag", str(index))

    with ThreadPoolExecutor(max_workers=8) as pool:
        results = list(pool.map(call_worker, range(64)))
    assert results == [(i * 2, f"tag:{i}") for i in range(64)]

    barrier = threading.Barrier(6)

    def distinct_worker(index: int):
        src = f"fn value():\n    return {index}\n"
        barrier.wait(timeout=5)
        module = ffi.load_source(src, source_path=f"worker_{index}.wh")
        return module.call("value")

    with ThreadPoolExecutor(max_workers=6) as pool:
        values = list(pool.map(distinct_worker, range(6)))
    assert values == list(range(6))
    assert len(ffi) <= 16


def main() -> int:
    rc = pytest.main([str(Path(__file__)), "-q", "-p", "no:cacheprovider"])
    if rc == pytest.ExitCode.OK:
        print(TOKEN)
    return int(rc)


if __name__ == "__main__":
    raise SystemExit(main())
