"""Tests for the ATLAS-088 chat template engine."""
import pytest

from atlas.tokenizer.chat_template import (
    ChatTemplate,
    ChatTemplateError,
    format_chat,
)

CONV = [
    {"role": "system", "content": "You are helpful."},
    {"role": "user", "content": "Hi"},
    {"role": "assistant", "content": "Hello!"},
]


def test_chatml_format():
    out = ChatTemplate("chatml").format(CONV)
    assert out == (
        "<|im_start|>system\nYou are helpful.<|im_end|>\n"
        "<|im_start|>user\nHi<|im_end|>\n"
        "<|im_start|>assistant\nHello!<|im_end|>\n"
        "<|im_start|>assistant\n"
    )


def test_llama3_format():
    out = ChatTemplate("llama3").format(CONV)
    assert out == (
        "<|start_header_id|>system<|end_header_id|>\n\nYou are helpful.<|eot_id|>"
        "<|start_header_id|>user<|end_header_id|>\n\nHi<|eot_id|>"
        "<|start_header_id|>assistant<|end_header_id|>\n\nHello!<|eot_id|>"
        "<|start_header_id|>assistant<|end_header_id|>\n\n"
    )


def test_raw_format():
    out = ChatTemplate("raw").format(CONV)
    assert out == (
        "system: You are helpful.\n"
        "user: Hi\n"
        "assistant: Hello!\n"
        "assistant: "
    )


def test_tool_role_accepted():
    out = ChatTemplate("chatml").format([{"role": "tool", "content": "42"}])
    assert out == "<|im_start|>tool\n42<|im_end|>\n<|im_start|>assistant\n"


def test_unsupported_role_rejected():
    with pytest.raises(ChatTemplateError) as exc:
        ChatTemplate("chatml").format([{"role": "admin", "content": "x"}])


    assert isinstance(exc.value, ChatTemplateError)
def test_unsupported_template_rejected():
    with pytest.raises(ChatTemplateError) as exc:
        ChatTemplate("mistral")


    assert isinstance(exc.value, ChatTemplateError)
def test_case_and_underscore_normalization():
    assert ChatTemplate("ChatML").format(CONV) == ChatTemplate("chatml").format(CONV)
    assert ChatTemplate("llama_3").format(CONV) == ChatTemplate("llama3").format(CONV)


def test_empty_messages():
    assert ChatTemplate("chatml").format([]) == "<|im_start|>assistant\n"
    assert ChatTemplate("raw").format([]) == "assistant: "


def test_missing_content_defaults_to_empty():
    out = ChatTemplate("chatml").format([{"role": "user"}])
    assert out == "<|im_start|>user\n<|im_end|>\n<|im_start|>assistant\n"


def test_non_string_content_rejected():
    with pytest.raises(ChatTemplateError) as exc:
        ChatTemplate("chatml").format([{"role": "user", "content": 42}])


    assert isinstance(exc.value, ChatTemplateError)
def test_format_chat_helper():
    assert format_chat("raw", CONV) == ChatTemplate("raw").format(CONV)


def test_call_duck_types_format():
    assert ChatTemplate("raw")(CONV) == ChatTemplate("raw").format(CONV)
