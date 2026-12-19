"""CPU-verifiable chat-template and streamed reasoning/tool-call parsing tests."""
from __future__ import annotations

import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from atlas.api.tool_calls import parse_assistant_message, parse_tool_calls
from atlas.tokenizer.chat_template import ChatTemplate, ChatTemplateError


def test_chatml_and_llama3_preserve_think_markup_as_content():
    content = "<think>reasoning</think>\nFinal answer"
    chatml = ChatTemplate("chatml").format([{"role": "assistant", "content": content}])
    llama3 = ChatTemplate("llama3").format([{"role": "assistant", "content": content}])
    assert content in chatml and content in llama3
    assert chatml.endswith("<|im_start|>assistant\n")
    assert llama3.endswith("<|start_header_id|>assistant<|end_header_id|>\n\n")


def test_tool_call_markup_can_be_split_across_stream_chunks():
    output = 'Checking.\n<tool_call>{"name":"lookup","arguments":{"q":"<think>x</think>"}}</tool_call> Done.'
    chunks = (output[:13], output[13:42], output[42:61], output[61:])
    assembled = "".join(chunks)
    message = parse_assistant_message(assembled)
    assert message["content"] == "Checking.\n Done."
    assert len(message["tool_calls"]) == 1
    call = message["tool_calls"][0]
    assert call["function"]["name"] == "lookup"
    assert json.loads(call["function"]["arguments"]) == {"q": "<think>x</think>"}


def test_tool_call_multiple_and_bare_json_opt_in():
    text = ('<tool_call>{"name":"one","arguments":{"n":1}}</tool_call>'
            '<tool_call>{"name":"two","parameters":{}}</tool_call>')
    calls = parse_tool_calls(text)
    assert [c["function"]["name"] for c in calls] == ["one", "two"]
    bare = '{"name":"search","arguments":{"query":"atlas"}}'
    assert parse_tool_calls(bare) == []
    assert parse_tool_calls(bare, allow_json=True)[0]["function"]["name"] == "search"


def test_invalid_templates_messages_and_tool_markup_fail_closed():
    for operation in (
        lambda: ChatTemplate("unknown"),
        lambda: ChatTemplate("chatml").format([{"role": "developer", "content": "x"}]),
        lambda: parse_assistant_message("</tool_call>"),
        lambda: parse_assistant_message('<tool_call>{"name":"f","arguments":{}}'),
    ):
        try:
            operation()
        except (ChatTemplateError, ValueError):
            pass
        else:
            raise AssertionError("invalid template/message/tool markup must be rejected")


def main():
    test_chatml_and_llama3_preserve_think_markup_as_content()
    test_tool_call_markup_can_be_split_across_stream_chunks()
    test_tool_call_multiple_and_bare_json_opt_in()
    test_invalid_templates_messages_and_tool_markup_fail_closed()
    print("SILICON-107 PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
