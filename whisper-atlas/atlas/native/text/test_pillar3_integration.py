"""Tests for the Pillar 3 tool-call and SSE round trip (ATLAS3-120)."""

import json
import os
import sys

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import pillar3_integration as p3  # noqa: E402
import tool_prompt_fmt as tf  # noqa: E402

openai = pytest.importorskip("openai")

NOW = lambda: 1700000000  # noqa: E731


@pytest.fixture(scope="module")
def model():
    return p3.ToolModel()


def user(text):
    return [{"role": "user", "content": text}]


def chat(body, model):
    status, out = p3.handle_chat(body, model, now=NOW)
    assert status == 200
    return out


# ---- end-to-end ----------------------------------------------------------------------------

def test_smoke_round_trip_passes_all_checks():
    results = p3.run_smoke()
    assert p3.check(results) == []


def test_smoke_returns_expected_values():
    r = p3.run_smoke()
    assert r["tool_name"] == "get_weather"
    assert r["tool_args"] == {"city": "Rome", "unit": "F"}
    assert r["final_text"] == "It is 18 degrees in Rome."


def test_main_prints_pass_token(capsys):
    assert p3.main() == 0
    assert p3.PASS_TOKEN in capsys.readouterr().out


def test_check_reports_each_failure():
    bad = {"tool_name": "x", "tool_args": {}, "finish_1": "stop", "final_text": "no",
           "finish_2": "length", "stream_name": None, "stream_args": {"a": 1}}
    problems = p3.check(bad)
    assert len(problems) == 7


# ---- tool model ------------------------------------------------------------------------------

def test_legal_calls_cover_every_city_and_unit():
    calls = p3.legal_calls()
    assert len(calls) == len(p3.CITIES) * len(p3.UNITS)
    assert len(set(calls)) == len(calls)


@pytest.mark.parametrize("city", p3.CITIES)
@pytest.mark.parametrize("unit_word,unit", [("", "C"), ("in fahrenheit", "F")])
def test_model_decodes_the_requested_call(model, city, unit_word, unit):
    raw = model.tool_call(f"weather in {city} {unit_word}".strip())
    assert raw == p3._call_text(city, unit)


def test_decoded_call_parses_with_the_qwen_parser(model):
    raw = model.tool_call("weather in Lima")
    calls = tf.parse_tool_calls(raw, "qwen")
    assert calls == [{"name": "get_weather", "arguments": {"city": "Lima", "unit": "C"}}]


def test_default_city_when_none_is_named(model):
    raw = model.tool_call("what is the weather")
    assert tf.parse_tool_calls(raw, "qwen")[0]["arguments"]["city"] == p3.CITIES[0]


# ---- handler: non-streaming ---------------------------------------------------------------------

def test_tool_call_response_shape(model):
    out = chat({"messages": user("weather in Rome"), "tools": [p3.WEATHER_TOOL]}, model)
    assert out["object"] == "chat.completion"
    choice = out["choices"][0]
    assert choice["finish_reason"] == "tool_calls"
    assert choice["message"]["content"] is None
    tc = choice["message"]["tool_calls"][0]
    assert tc["type"] == "function" and tc["id"].startswith("call_")
    assert json.loads(tc["function"]["arguments"]) == {"city": "Rome", "unit": "C"}


def test_no_tools_gives_plain_content(model):
    out = chat({"messages": user("hi")}, model)
    msg = out["choices"][0]["message"]
    assert msg["content"] == "Hello." and "tool_calls" not in msg
    assert out["choices"][0]["finish_reason"] == "stop"


def test_tool_choice_none_hides_tools(model):
    out = chat({"messages": user("weather in Rome"), "tools": [p3.WEATHER_TOOL],
                "tool_choice": "none"}, model)
    assert out["choices"][0]["finish_reason"] == "stop"


def test_tool_result_turn_returns_text(model):
    msgs = user("weather in Rome") + [
        {"role": "assistant", "content": None, "tool_calls": [{"id": "c1", "type": "function",
         "function": {"name": "get_weather", "arguments": '{"city": "Rome"}'}}]},
        {"role": "tool", "tool_call_id": "c1", "content": "sunny"}]
    out = chat({"messages": msgs, "tools": [p3.WEATHER_TOOL]}, model)
    assert out["choices"][0]["message"]["content"] == "It is 18 degrees in Rome."


def test_usage_is_not_fabricated(model):
    out = chat({"messages": user("hi")}, model)
    assert "usage" not in out


# ---- handler: streaming ---------------------------------------------------------------------------

def stream_lines(body, model):
    status, it = p3.handle_chat(dict(body, stream=True), model, now=NOW)
    assert status == 200 and not isinstance(it, dict)
    return list(it)


def test_stream_ends_with_done(model):
    lines = stream_lines({"messages": user("weather in Rome"), "tools": [p3.WEATHER_TOOL]},
                         model)
    assert lines[-1] == "data: [DONE]\n\n"


def test_stream_tool_arguments_reassemble(model):
    lines = stream_lines({"messages": user("weather in Lima"), "tools": [p3.WEATHER_TOOL]},
                         model)
    parts = []
    for line in lines[:-1]:
        d = json.loads(line[len("data: "):])
        for tcd in d["choices"][0]["delta"].get("tool_calls", []):
            parts.append(tcd["function"].get("arguments", ""))
    assert json.loads("".join(parts)) == {"city": "Lima", "unit": "C"}


def test_stream_finish_reason_on_last_chunk(model):
    lines = stream_lines({"messages": user("weather in Rome"), "tools": [p3.WEATHER_TOOL]},
                         model)
    last = json.loads(lines[-2][len("data: "):])
    assert last["choices"][0]["finish_reason"] == "tool_calls"


def test_stream_text_reply_reassembles(model):
    lines = stream_lines({"messages": user("hi")}, model)
    text = "".join(json.loads(l[len("data: "):])["choices"][0]["delta"].get("content", "")
                   for l in lines[:-1])
    assert text == "Hello."


def test_stream_chunks_share_one_id(model):
    lines = stream_lines({"messages": user("hi")}, model)
    ids = {json.loads(l[len("data: "):])["id"] for l in lines[:-1]}
    assert len(ids) == 1


# ---- validation -------------------------------------------------------------------------------------

def test_messages_required(model):
    with pytest.raises(p3.ChatError, match="messages"):
        p3.handle_chat({"messages": []}, model)


def test_non_object_body_rejected(model):
    with pytest.raises(p3.ChatError):
        p3.handle_chat(["x"], model)


def test_bad_tool_schema_rejected(model):
    bad = {"type": "function", "function": {"name": "bad name!"}}
    with pytest.raises(p3.ChatError, match="invalid tool name"):
        p3.handle_chat({"messages": user("hi"), "tools": [bad]}, model)


def test_unsupported_tool_choice_rejected(model):
    with pytest.raises(p3.ChatError, match="tool_choice"):
        p3.handle_chat({"messages": user("hi"), "tool_choice": "required"}, model)


def test_stream_flag_must_be_boolean(model):
    with pytest.raises(p3.ChatError, match="stream"):
        p3.handle_chat({"messages": user("hi"), "stream": "yes"}, model)


def test_tools_must_be_a_list(model):
    with pytest.raises(p3.ChatError, match="tools"):
        p3.handle_chat({"messages": user("hi"), "tools": {"a": 1}}, model)


# ---- SDK round trip (real openai client against the live server) ----------------------------------------

def test_sdk_sees_tool_call_and_streamed_arguments_agree():
    server = p3.make_server(p3.ToolModel())
    try:
        client = openai.OpenAI(base_url=f"http://127.0.0.1:{server.server_address[1]}/v1",
                               api_key="k", max_retries=0)
        q = user("weather in Lima")
        whole = client.chat.completions.create(model="m", messages=q, tools=[p3.WEATHER_TOOL])
        tc = whole.choices[0].message.tool_calls[0]
        stream = client.chat.completions.create(model="m", messages=q, tools=[p3.WEATHER_TOOL],
                                                stream=True)
        parts = [d.function.arguments for ch in stream
                 for d in (ch.choices[0].delta.tool_calls or []) if d.function and d.function.arguments]
        assert json.loads("".join(parts)) == json.loads(tc.function.arguments)
    finally:
        server.shutdown()
        server.server_close()


if __name__ == "__main__":
    code = pytest.main([__file__, "-p", "no:cacheprovider", "-v", *sys.argv[1:]])
    if code == 0:
        print("ATLAS3-120-R2 PASS")
    raise SystemExit(code)
