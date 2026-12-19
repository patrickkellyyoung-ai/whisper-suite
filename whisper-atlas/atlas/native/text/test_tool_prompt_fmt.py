"""Tests for the OpenAI tools / tool_choice prompt formatter (ATLAS3-089)."""

import json
import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import tool_prompt_fmt as tf  # noqa: E402


def weather_tool(name="get_weather"):
    return {"type": "function", "function": {
        "name": name,
        "description": "Get the weather",
        "parameters": {"type": "object",
                       "properties": {"city": {"type": "string"}},
                       "required": ["city"]}}}


def time_tool():
    return {"type": "function", "function": {
        "name": "get_time",
        "parameters": {"type": "object", "properties": {"tz": {"type": "string"}}}}}


MSGS = [{"role": "user", "content": "What's the weather in Paris?"}]


# ---- validation ------------------------------------------------------------------

def test_validate_accepts_well_formed_tool():
    out = tf.validate_tools([weather_tool()])
    assert out[0]["function"]["name"] == "get_weather"


def test_validate_fills_default_parameters():
    t = {"type": "function", "function": {"name": "ping"}}
    out = tf.validate_tools([t])
    assert out[0]["function"]["parameters"] == {"type": "object", "properties": {}}


def test_validate_rejects_non_function_type():
    with pytest.raises(tf.ToolFormatError, match="function"):
        tf.validate_tools([{"type": "retrieval", "function": {"name": "x"}}])


def test_validate_rejects_bad_name_characters():
    with pytest.raises(tf.ToolFormatError, match="invalid tool name"):
        tf.validate_tools([weather_tool("get weather!")])


def test_validate_rejects_overlong_name():
    with pytest.raises(tf.ToolFormatError, match="invalid tool name"):
        tf.validate_tools([weather_tool("a" * 65)])


def test_validate_rejects_duplicate_names():
    with pytest.raises(tf.ToolFormatError, match="duplicate"):
        tf.validate_tools([weather_tool(), weather_tool()])


def test_validate_rejects_non_object_parameters():
    t = {"type": "function", "function": {"name": "x", "parameters": "nope"}}
    with pytest.raises(tf.ToolFormatError, match="parameters"):
        tf.validate_tools([t])


# ---- tool_choice ---------------------------------------------------------------------

def test_default_choice_is_auto_with_all_tools():
    tools = tf.validate_tools([weather_tool(), time_tool()])
    vis, mode = tf.resolve_choice(tools, None)
    assert mode == "auto" and len(vis) == 2


def test_none_choice_hides_tools():
    tools = tf.validate_tools([weather_tool()])
    vis, mode = tf.resolve_choice(tools, "none")
    assert vis == [] and mode == "none"


def test_required_choice_keeps_all_tools():
    tools = tf.validate_tools([weather_tool(), time_tool()])
    vis, mode = tf.resolve_choice(tools, "required")
    assert mode == "required" and len(vis) == 2


def test_required_without_tools_rejected():
    with pytest.raises(tf.ToolFormatError, match="at least one"):
        tf.resolve_choice([], "required")


def test_named_choice_restricts_to_that_tool():
    tools = tf.validate_tools([weather_tool(), time_tool()])
    vis, mode = tf.resolve_choice(tools, {"type": "function", "function": {"name": "get_time"}})
    assert [t["function"]["name"] for t in vis] == ["get_time"]
    assert mode == "required"


def test_named_choice_unknown_tool_rejected():
    tools = tf.validate_tools([weather_tool()])
    with pytest.raises(tf.ToolFormatError, match="unknown tool"):
        tf.resolve_choice(tools, {"type": "function", "function": {"name": "nope"}})


def test_unsupported_choice_rejected():
    with pytest.raises(tf.ToolFormatError, match="unsupported"):
        tf.resolve_choice([], 42)


# ---- prompt rendering ----------------------------------------------------------------

def test_qwen_prompt_contains_tools_block_and_schema():
    p = tf.format_prompt(MSGS, [weather_tool()], style="qwen")
    assert "<tools>" in p and "</tools>" in p
    assert '"name": "get_weather"' in p
    assert p.endswith("<|im_start|>assistant\n")


def test_qwen_prompt_gives_tool_call_instructions():
    p = tf.format_prompt(MSGS, [weather_tool()], style="qwen")
    assert "<tool_call>" in p


def test_hermes_uses_its_own_preamble():
    p = tf.format_prompt(MSGS, [weather_tool()], style="hermes")
    assert "function calling AI model" in p
    assert "<tools>" in p


def test_llama_prompt_uses_header_tokens_and_json_schema():
    p = tf.format_prompt(MSGS, [weather_tool()], style="llama")
    assert p.startswith("<|begin_of_text|>")
    assert "<|start_header_id|>system<|end_header_id|>" in p
    assert '"name": "get_weather"' in p
    assert "<tools>" not in p


def test_none_choice_emits_no_tool_block():
    p = tf.format_prompt(MSGS, [weather_tool()], tool_choice="none", style="qwen")
    assert "<tools>" not in p and "get_weather" not in p


def test_required_adds_must_call_sentence():
    p = tf.format_prompt(MSGS, [weather_tool()], tool_choice="required", style="qwen")
    assert "You must call one of the functions" in p


def test_named_choice_only_shows_that_schema():
    p = tf.format_prompt(MSGS, [weather_tool(), time_tool()],
                         tool_choice={"type": "function", "function": {"name": "get_time"}},
                         style="qwen")
    assert "get_time" in p and "get_weather" not in p


def test_no_tools_means_plain_chat():
    p = tf.format_prompt(MSGS, [], style="qwen")
    assert "<tools>" not in p
    assert "<|im_start|>user\nWhat's the weather in Paris?<|im_end|>" in p


def test_custom_system_message_is_kept():
    msgs = [{"role": "system", "content": "Be terse."}] + MSGS
    p = tf.format_prompt(msgs, [weather_tool()], style="qwen")
    assert "Be terse." in p


def test_tool_result_is_rendered_as_tool_response():
    msgs = MSGS + [{"role": "assistant", "content": "",
                     "tool_calls": [{"function": {"name": "get_weather",
                                                  "arguments": {"city": "Paris"}}}]},
                    {"role": "tool", "content": "18C and sunny"}]
    p = tf.format_prompt(msgs, [weather_tool()], style="qwen")
    assert "<tool_response>\n18C and sunny\n</tool_response>" in p
    assert '"arguments": {"city": "Paris"}' in p


def test_llama_tool_result_uses_ipython_header():
    msgs = MSGS + [{"role": "tool", "content": "18C"}]
    p = tf.format_prompt(msgs, [weather_tool()], style="llama")
    assert "<|start_header_id|>ipython<|end_header_id|>\n\n18C" in p


def test_prompt_without_generation_prompt():
    p = tf.format_prompt(MSGS, [weather_tool()], style="qwen", add_generation_prompt=False)
    assert not p.endswith("<|im_start|>assistant\n")


def test_unknown_style_rejected():
    with pytest.raises(tf.ToolFormatError, match="style"):
        tf.format_prompt(MSGS, [], style="mistral")


def test_string_arguments_are_parsed_to_objects():
    msgs = [{"role": "assistant", "content": "",
             "tool_calls": [{"function": {"name": "get_weather",
                                          "arguments": '{"city": "Oslo"}'}}]}]
    p = tf.format_prompt(msgs, [weather_tool()], style="qwen")
    assert '"arguments": {"city": "Oslo"}' in p


def test_invalid_string_arguments_rejected():
    msgs = [{"role": "assistant", "content": "",
             "tool_calls": [{"function": {"name": "get_weather", "arguments": "{bad"}}]}]
    with pytest.raises(tf.ToolFormatError, match="JSON"):
        tf.format_prompt(msgs, [weather_tool()], style="qwen")


# ---- parsing model output -------------------------------------------------------------

def test_parse_single_qwen_call():
    out = '<tool_call>\n{"name": "get_weather", "arguments": {"city": "Paris"}}\n</tool_call>'
    assert tf.parse_tool_calls(out, "qwen") == [
        {"name": "get_weather", "arguments": {"city": "Paris"}}]


def test_parse_multiple_calls_in_order():
    out = ('<tool_call>{"name": "a", "arguments": {}}</tool_call>'
           '<tool_call>{"name": "b", "arguments": {"x": 1}}</tool_call>')
    names = [c["name"] for c in tf.parse_tool_calls(out, "hermes")]
    assert names == ["a", "b"]


def test_parse_llama_json_lines():
    out = '{"name": "get_time", "parameters": {"tz": "UTC"}}'
    assert tf.parse_tool_calls(out, "llama") == [
        {"name": "get_time", "arguments": {"tz": "UTC"}}]


def test_parse_no_call_returns_empty():
    assert tf.parse_tool_calls("Just a normal answer.", "qwen") == []


def test_parse_rejects_bad_json():
    with pytest.raises(tf.ToolFormatError, match="valid JSON"):
        tf.parse_tool_calls("<tool_call>{oops}</tool_call>", "qwen")


def test_parse_rejects_missing_name():
    with pytest.raises(tf.ToolFormatError, match="name"):
        tf.parse_tool_calls('<tool_call>{"arguments": {}}</tool_call>', "qwen")


def test_parse_rejects_non_object_arguments():
    with pytest.raises(tf.ToolFormatError, match="object"):
        tf.parse_tool_calls('<tool_call>{"name": "x", "arguments": [1]}</tool_call>', "qwen")


def test_parse_unknown_style_rejected():
    with pytest.raises(tf.ToolFormatError):
        tf.parse_tool_calls("", "gpt")


@pytest.mark.parametrize("style", ["qwen", "hermes"])
def test_round_trip_qwen_style_call(style):
    call = {"name": "get_weather", "arguments": {"city": "Lima"}}
    out = f"<tool_call>\n{json.dumps(call)}\n</tool_call>"
    assert tf.parse_tool_calls(out, style) == [call]


def test_round_trip_llama_style_call():
    call = {"name": "get_time", "arguments": {"tz": "Asia/Tokyo"}}
    out = json.dumps({"name": call["name"], "parameters": call["arguments"]})
    assert tf.parse_tool_calls(out, "llama") == [call]


def test_rendered_history_call_parses_back_with_same_name_and_args():
    msgs = [{"role": "assistant", "content": "",
             "tool_calls": [{"function": {"name": "get_weather",
                                          "arguments": {"city": "Rome"}}}]}]
    prompt = tf.format_prompt(msgs, [weather_tool()], style="qwen", add_generation_prompt=False)
    # Parse only the assistant turn: the system turn carries a literal
    # <tool_call></tool_call> instruction that is not a call.
    turn = prompt.split("<|im_start|>assistant\n", 1)[1].split("<|im_end|>", 1)[0]
    recovered = tf.parse_tool_calls(turn, "qwen")
    assert recovered == [{"name": "get_weather", "arguments": {"city": "Rome"}}]


if __name__ == "__main__":
    code = pytest.main([__file__, "-p", "no:cacheprovider", "-v", *sys.argv[1:]])
    if code == 0:
        print("ATLAS3-089-R2 PASS")
    raise SystemExit(code)
