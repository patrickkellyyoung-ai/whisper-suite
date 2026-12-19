"""WHISP-212: Tests for default arguments, named arguments & variadic `*args`."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from whisper_lang.vm.call_args import bind_call_args, parse_param_list


def test_positional_and_default_args() -> None:
    params = parse_param_list("a, b=10, c='hi'")
    assert bind_call_args(params, [1]) == {"a": 1, "b": 10, "c": "hi"}
    assert bind_call_args(params, [1, 2, "yo"]) == {"a": 1, "b": 2, "c": "yo"}


def test_keyword_args() -> None:
    params = parse_param_list("host, port=8080, tls=False")
    assert bind_call_args(params, ["localhost"], {"tls": True}) == {
        "host": "localhost",
        "port": 8080,
        "tls": True,
    }


def test_variadic_args() -> None:
    params = parse_param_list("head, *tail")
    assert bind_call_args(params, [1, 2, 3, 4]) == {"head": 1, "tail": (2, 3, 4)}
    assert bind_call_args(params, [1]) == {"head": 1, "tail": ()}


def test_error_cases() -> None:
    params = parse_param_list("a, b=2")
    try:
        bind_call_args(params, [])
        raise AssertionError("expected TypeError for missing required arg")
    except TypeError:
        pass

    try:
        bind_call_args(params, [1], {"a": 99})
        raise AssertionError("expected TypeError for duplicate arg")
    except TypeError:
        pass


def main() -> int:
    test_positional_and_default_args()
    test_keyword_args()
    test_variadic_args()
    test_error_cases()
    print("WHISP-212 PASS: positional, keyword, default & variadic call args verified")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
