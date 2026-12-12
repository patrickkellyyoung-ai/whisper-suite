"""ATLAS-421 acceptance tests: GGUF Jinja2 chat template engine.

Renders multi-turn + system + tool prompts across the five named templates
(ChatML, Llama-3, Gemma, DeepSeek, Mistral) and verifies GGUF-metadata
extraction, sandboxing, and error handling.
"""
from __future__ import annotations

import pytest

from atlas.tokenizer.gguf_chat_template import (
    BUILTIN_TEMPLATES,
    ChatTemplateError,
    GgufChatTemplate,
    format_chat,
)

CONV = [
    {"role": "system", "content": "You are a helpful assistant."},
    {"role": "user", "content": "What is 2+2?"},
    {"role": "assistant", "content": "4."},
    {"role": "user", "content": "And 3+3?"},
]

TOOL_CONV = [
    {"role": "user", "content": "What's the weather in Paris?"},
    {
        "role": "assistant",
        "content": "",
        "tool_calls": [
            {"function": {"name": "get_weather", "arguments": '{"city":"Paris"}'}}
        ],
    },
    {"role": "tool", "content": '{"temp": 18, "unit": "C"}'},
]


def test_builtin_templates_cover_five_families():
    for name in ("chatml", "llama3", "gemma", "deepseek", "mistral"):
        assert name in BUILTIN_TEMPLATES
        assert isinstance(BUILTIN_TEMPLATES[name], str) and BUILTIN_TEMPLATES[name].strip()


def test_chatml_multi_turn_system_and_generation_prompt():
    out = format_chat("chatml", CONV)
    assert "<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n" in out
    assert "<|im_start|>user\nWhat is 2+2?<|im_end|>\n" in out
    assert "<|im_start|>assistant\n4.<|im_end|>\n" in out
    assert out.endswith("<|im_start|>assistant\n")
    assert out.count("<|im_start|>") == 5  # 4 turns + generation prompt


def test_llama3_multi_turn_system():
    out = format_chat("llama3", CONV)
    assert (
        "<|start_header_id|>system<|end_header_id|>\n\nYou are a helpful assistant.<|eot_id|>"
        in out
    )
    assert "<|start_header_id|>user<|end_header_id|>\n\nWhat is 2+2?<|eot_id|>" in out
    assert out.endswith("<|start_header_id|>assistant<|end_header_id|>\n\n")


def test_gemma_multi_turn_system():
    out = format_chat("gemma", CONV)
    assert "<start_of_turn>user\nWhat is 2+2?<end_of_turn>\n" in out
    assert "<start_of_turn>model\n4.<end_of_turn>\n" in out
    assert out.endswith("<start_of_turn>model\n")


def test_deepseek_multi_turn_system():
    out = format_chat("deepseek", CONV)
    assert "<｜User｜>What is 2+2?" in out
    assert "<｜Assistant｜>4." in out
    assert out.endswith("<｜Assistant｜>")


def test_mistral_multi_turn_system():
    out = format_chat("mistral", CONV)
    assert "[INST] What is 2+2? [/INST]" in out
    assert "You are a helpful assistant.\n\n" in out


def test_tool_prompt_chatml():
    out = format_chat("chatml", TOOL_CONV)
    assert "<|im_start|>tool\n" in out
    assert '{"temp": 18' in out


def test_tool_prompt_deepseek():
    out = format_chat("deepseek", TOOL_CONV)
    assert "get_weather" in out
    assert "Paris" in out


def test_add_generation_prompt_false():
    out = format_chat("chatml", CONV, add_generation_prompt=False)
    assert not out.endswith("<|im_start|>assistant\n")
    assert out.count("<|im_start|>") == 4


def test_from_metadata_extracts_template_and_specials():
    meta = {
        "tokenizer.chat_template": BUILTIN_TEMPLATES["chatml"],
        "tokenizer.ggml.bos_token": "<|im_start|>",
        "tokenizer.ggml.eos_token": "<|im_end|>",
    }
    t = GgufChatTemplate.from_metadata(meta)
    out = t.format([{"role": "user", "content": "Hi"}])
    assert "<|im_start|>user\nHi<|im_end|>\n" in out


def test_from_metadata_missing_template_raises():
    with pytest.raises(ChatTemplateError):
        GgufChatTemplate.from_metadata({})


def test_unsupported_role_rejected():
    with pytest.raises(ChatTemplateError):
        format_chat("chatml", [{"role": "admin", "content": "x"}])


def test_non_string_content_rejected():
    with pytest.raises(ChatTemplateError):
        format_chat("chatml", [{"role": "user", "content": 42}])


def test_empty_template_rejected():
    with pytest.raises(ChatTemplateError):
        GgufChatTemplate("")


def test_messages_must_be_sequence():
    with pytest.raises(ChatTemplateError):
        format_chat("chatml", {"role": "user", "content": "x"})


def test_sandbox_blocks_unsafe_template():
    # A malicious GGUF template must not be able to read files or import.
    # SandboxedEnvironment blocks attribute access to dunder/private members,
    # so the render must fail rather than execute the payload.
    evil = "{{ ''.__class__.__mro__[1].__subclasses__() }}"
    t = GgufChatTemplate(evil)
    with pytest.raises(ChatTemplateError):
        t.format([{"role": "user", "content": "x"}])


def test_raise_exception_surfaces_error():
    t = GgufChatTemplate("{{ raise_exception('boom') }}")
    with pytest.raises(ChatTemplateError):
        t.format([{"role": "user", "content": "x"}])
