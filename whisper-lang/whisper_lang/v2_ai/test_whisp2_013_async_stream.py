import asyncio

import pytest

from whisper_lang.frontend.unified_parser import ParseError, parse_module
from whisper_lang.v2_ai.async_stream import AsyncStream, run_for_await, stream_element_type


def test_nested_type_and_actual_parsed_for_await_runs_with_backpressure():
    source = (
        "async fn tokens(input: stream<list[str?]>) {\n"
        "    for await token in input { emit(token) }\n}"
    )
    (function,) = parse_module(source).items
    assert stream_element_type(function.params[0].type) == "list[str?]"
    (loop,) = function.body.body
    events = []

    async def producer():
        try:
            for value in [["one"], ["two"], [None]]:
                events.append(("read", value))
                yield value
        finally:
            events.append(("closed", None))

    async def body(block, name, value):
        assert block.body[0].expr.args[0].ident == name == "token"
        await asyncio.sleep(0)
        events.append(("emit", value))
        return value != ["two"]

    asyncio.run(run_for_await(loop, {"input": AsyncStream(producer(), list)}, body))
    assert events == [
        ("read", ["one"]), ("emit", ["one"]), ("read", ["two"]), ("emit", ["two"]), ("closed", None),
    ]


def test_stream_type_mismatch_is_reported_and_producer_closed():
    closed = []
    source = "async fn take(s: stream<int>) { for await token in s { emit(token) } }"
    loop = parse_module(source).items[0].body.body[0]

    async def producer():
        try:
            yield True
        finally:
            closed.append(True)

    async def body(block, name, value):
        pytest.fail("A boolean must not reach an integer stream consumer")

    with pytest.raises(TypeError, match="expects int, got bool"):
        asyncio.run(run_for_await(loop, {"s": AsyncStream(producer(), int)}, body))
    assert closed == [True]


def test_for_await_syntax_requires_async_context_and_keeps_regular_for():
    source = "fn invalid(s: stream<str>) { for await item in s { emit(item) } }"
    with pytest.raises(ParseError, match="for await requires an async function"):
        parse_module(source)
    with pytest.raises(ParseError, match="expected '>'"):
        parse_module("async fn missing(s: stream<str) {}")
    (function,) = parse_module("fn regular(xs: list[str]) { for await in xs { emit(1) } }").items
    assert not function.body.body[0].is_async
