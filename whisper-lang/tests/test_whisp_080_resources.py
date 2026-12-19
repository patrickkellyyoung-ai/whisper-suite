import socket
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from whisper_lang.runtime.resources import (
    ResourceError, ResourceScope, ResultPropagation, propagate_result,
)
from whisper_lang.vm.values import Int, Result, Str


def test_real_file_closes_on_successful_function_return(tmp_path):
    path = tmp_path / "output.txt"
    handles = []

    def write():
        with ResourceScope() as scope:
            file = scope.own(path.open("w", encoding="utf-8"))
            handles.append(file)
            file.write("guest output")
            return Result(True, Int(12))

    result = write()
    assert result == Result(True, Int(12)) and handles[0].closed
    assert path.read_text(encoding="utf-8") == "guest output"


def test_file_and_real_socketpair_close_on_guest_result_propagation(tmp_path):
    error_result = Result(False, Str("network decode failed"))
    handles = []
    with pytest.raises(ResultPropagation) as caught:
        with ResourceScope() as outer:
            file = outer.own((tmp_path / "error.log").open("w", encoding="utf-8"))
            handles.append(file)
            with ResourceScope() as inner:
                a, b = socket.socketpair()
                handles.extend((a, b))
                inner.own(a)
                inner.own(b)
                a.settimeout(2)
                b.settimeout(2)
                a.sendall(b"real packet")
                assert b.recv(11) == b"real packet"
                file.write("received packet before error")
                propagate_result(error_result)
    assert caught.value.result is error_result and caught.value.code == "RESULT_ERROR"
    assert file.closed and a.fileno() == b.fileno() == -1
    assert (tmp_path / "error.log").read_text(encoding="utf-8") == "received packet before error"


def test_normal_error_result_return_also_closes_handle(tmp_path):
    handles = []
    error = Result(False, Str("parse error"))

    def guest():
        with ResourceScope() as scope:
            handles.append(scope.own((tmp_path / "data").open("wb")))
            return error

    assert guest() is error and handles[0].closed
    value = Int(42)
    assert propagate_result(Result(True, value)) is value


def test_real_python_error_preserved_and_defer_order_is_lifo(tmp_path):
    order = []
    error = ArithmeticError("guest arithmetic failed")
    with pytest.raises(ArithmeticError) as caught:
        with ResourceScope() as scope:
            file = scope.own((tmp_path / "handle").open("wb"))
            scope.defer(order.append, "outer")
            with ResourceScope() as inner:
                inner.defer(order.append, "first")
                inner.defer(order.append, "second")
                raise error
    assert caught.value is error and file.closed
    assert order == ["second", "first", "outer"]


def test_failing_cleanup_still_closes_file_and_socket_and_propagates(tmp_path):
    error = OSError("deferred callback failure")
    order = []

    def fail():
        order.append("failed")
        raise error

    a, b = socket.socketpair()
    try:
        with pytest.raises(OSError) as caught:
            with ResourceScope() as scope:
                file = scope.own((tmp_path / "cleanup").open("wb"))
                scope.own(a)
                scope.defer(order.append, "after failure")
                scope.defer(fail)
        assert caught.value is error
        assert file.closed and a.fileno() == -1
        assert order == ["failed", "after failure"]
    finally:
        a.close()
        b.close()


def test_duplicate_ownership_and_explicit_close_do_not_repeat_callbacks(tmp_path):
    order = []
    scope = ResourceScope()
    with scope:
        file = scope.own((tmp_path / "idempotent").open("wb"))
        assert scope.own(file) is file
        scope.defer(order.append, "closed")
        scope.close()
        assert file.closed
    scope.close()
    assert order == ["closed"]
    with pytest.raises(ResourceError, match="active"):
        scope.defer(order.append, "invalid")
    with pytest.raises(ResourceError, match="reentered"):
        with scope:
            order.append("unreachable")


def test_invalid_resource_and_result_contract_fail_explicitly():
    with ResourceScope() as scope:
        with pytest.raises(ResourceError):
            scope.own(object())
        with pytest.raises(ResourceError):
            scope.defer(None)
    with pytest.raises(ResourceError, match="Result"):
        propagate_result({"ok": False})


def main() -> int:
    result = pytest.main([__file__, "-q"])
    if result == 0:
        print("WHISP_080_TESTS_OK")
    return result


if __name__ == "__main__":
    raise SystemExit(main())
