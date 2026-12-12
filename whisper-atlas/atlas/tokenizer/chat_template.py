"""Chat template engine: ChatML, Llama-3, and raw (ATLAS-088).

Formats ``system``/``user``/``assistant``/``tool`` messages into a model-specific
prompt string. Unsupported roles are rejected. Pure Python, no numpy/torch.
"""
from __future__ import annotations

import sys
from typing import Mapping, Optional, Sequence

SUPPORTED_ROLES = ("system", "user", "assistant", "tool")

# ChatML delimiters
_IM_START = "<|im_start|>"
_IM_END = "<|im_end|>"

# Llama-3 delimiters
_L3_START = "<|start_header_id|>"
_L3_END = "<|end_header_id|>"
_L3_EOT = "<|eot_id|>"


class ChatTemplateError(ValueError):
    pass


def _validate_message(msg: Mapping[str, object]) -> tuple[str, str]:
    if not isinstance(msg, Mapping):
        raise ChatTemplateError(f"message must be a mapping, got {type(msg).__name__}")
    role = msg.get("role")
    if role not in SUPPORTED_ROLES:
        raise ChatTemplateError(f"unsupported role {role!r}; expected one of {SUPPORTED_ROLES}")
    content = msg.get("content")
    if content is None:
        content = ""
    if not isinstance(content, str):
        raise ChatTemplateError(f"content must be a string, got {type(content).__name__}")
    return role, content


def _chatml(messages: Sequence[Mapping[str, object]]) -> str:
    parts: list[str] = []
    for msg in messages:
        role, content = _validate_message(msg)
        parts.append(f"{_IM_START}{role}\n{content}{_IM_END}\n")
    parts.append(f"{_IM_START}assistant\n")
    return "".join(parts)


def _llama3(messages: Sequence[Mapping[str, object]]) -> str:
    parts: list[str] = []
    for msg in messages:
        role, content = _validate_message(msg)
        parts.append(f"{_L3_START}{role}{_L3_END}\n\n{content}{_L3_EOT}")
    parts.append(f"{_L3_START}assistant{_L3_END}\n\n")
    return "".join(parts)


def _raw(messages: Sequence[Mapping[str, object]]) -> str:
    parts: list[str] = []
    for msg in messages:
        role, content = _validate_message(msg)
        parts.append(f"{role}: {content}\n")
    parts.append("assistant: ")
    return "".join(parts)


_TEMPLATES = {
    "chatml": _chatml,
    "llama3": _llama3,
    "llama-3": _llama3,
    "raw": _raw,
}


class ChatTemplate:
    """Format a message list into a model-specific prompt string.

    Parameters
    ----------
    template:
        One of ``"chatml"``, ``"llama3"``, or ``"raw"`` (case-insensitive,
        ``_``/``-`` normalized).
    """

    def __init__(self, template: str) -> None:
        key = (template or "").strip().lower().replace("_", "-")
        if key not in _TEMPLATES:
            raise ChatTemplateError(f"unsupported template {template!r}; expected chatml, llama3, or raw")
        self.template = key
        self._fn = _TEMPLATES[key]

    def format(self, messages: Sequence[Mapping[str, object]]) -> str:
        if not isinstance(messages, (list, tuple)):
            raise ChatTemplateError("messages must be a list or tuple")
        return self._fn(messages)

    def __call__(self, messages: Sequence[Mapping[str, object]]) -> str:
        return self.format(messages)


def format_chat(template: str, messages: Sequence[Mapping[str, object]]) -> str:
    """One-shot helper: build a ``ChatTemplate`` and format ``messages``."""
    return ChatTemplate(template).format(messages)


def _self_test() -> None:
    conv = [
        {"role": "system", "content": "You are helpful."},
        {"role": "user", "content": "Hi"},
        {"role": "assistant", "content": "Hello!"},
    ]

    chatml = ChatTemplate("chatml").format(conv)
    assert chatml == (
        "<|im_start|>system\nYou are helpful.<|im_end|>\n"
        "<|im_start|>user\nHi<|im_end|>\n"
        "<|im_start|>assistant\nHello!<|im_end|>\n"
        "<|im_start|>assistant\n"
    )

    llama3 = ChatTemplate("llama3").format(conv)
    assert llama3 == (
        "<|start_header_id|>system<|end_header_id|>\n\nYou are helpful.<|eot_id|>"
        "<|start_header_id|>user<|end_header_id|>\n\nHi<|eot_id|>"
        "<|start_header_id|>assistant<|end_header_id|>\n\nHello!<|eot_id|>"
        "<|start_header_id|>assistant<|end_header_id|>\n\n"
    )

    raw = ChatTemplate("raw").format(conv)
    assert raw == (
        "system: You are helpful.\n"
        "user: Hi\n"
        "assistant: Hello!\n"
        "assistant: "
    )

    # tool role is accepted
    tool = ChatTemplate("chatml").format([{"role": "tool", "content": "42"}])
    assert tool == "<|im_start|>tool\n42<|im_end|>\n<|im_start|>assistant\n"

    # unsupported role rejected
    try:
        ChatTemplate("chatml").format([{"role": "admin", "content": "x"}])
        raise AssertionError("unsupported role must fail")
    except ChatTemplateError:
        pass

    # unsupported template rejected
    try:
        ChatTemplate("mistral")
        raise AssertionError("unsupported template must fail")
    except ChatTemplateError:
        pass

    # case/underscore normalization
    assert ChatTemplate("ChatML").format(conv) == chatml
    assert ChatTemplate("llama_3").format(conv) == llama3

    print("ATLAS-088 CHAT TEMPLATE OK")


def main(argv: Optional[Sequence[str]] = None) -> int:
    if argv is None and len(sys.argv) == 1:
        _self_test()
        return 0
    raise SystemExit("chat_template.py runs its self-test with no arguments")


if __name__ == "__main__":
    raise SystemExit(main())
