"""SILICON-088: Jinja-lite Chat Template Engine.

Renders chat messages into model-specific prompt formats for ChatML,
Qwen3/4, Gemma-4, Llama-3, and Mistral — zero llama.cpp dependency.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional


@dataclass(frozen=True)
class ChatMessage:
    """A single chat message."""
    role: str  # "system" | "user" | "assistant"
    content: str


class ChatTemplateError(ValueError):
    """Raised when template rendering fails."""


# --- Template definitions -------------------------------------------------

CHATML_TEMPLATE = (
    "{% for msg in messages %}"
    "<|im_start|>{{ msg.role }}\n{{ msg.content }}<|im_end|>\n"
    "{% endfor %}"
    "{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}"
)

QWEN_TEMPLATE = (
    "{% for msg in messages %}"
    "<|im_start|>{{ msg.role }}\n{{ msg.content }}<|im_end|>\n"
    "{% endfor %}"
    "{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}"
)

GEMMA_TEMPLATE = (
    "{% for msg in messages %}"
    "{% if msg.role == 'system' %}"
    "<start_of_turn>user\n{{ msg.content }}<end_of_turn>\n"
    "{% elif msg.role == 'user' %}"
    "<start_of_turn>user\n{{ msg.content }}<end_of_turn>\n"
    "{% elif msg.role == 'assistant' %}"
    "<start_of_turn>model\n{{ msg.content }}<end_of_turn>\n"
    "{% endif %}"
    "{% endfor %}"
    "{% if add_generation_prompt %}<start_of_turn>model\n{% endif %}"
)

LLAMA3_TEMPLATE = (
    "{% for msg in messages %}"
    "{% if msg.role == 'system' %}"
    "<|start_header_id|>system<|end_header_id|>\n\n{{ msg.content }}<|eot_id|>"
    "{% elif msg.role == 'user' %}"
    "<|start_header_id|>user<|end_header_id|>\n\n{{ msg.content }}<|eot_id|>"
    "{% elif msg.role == 'assistant' %}"
    "<|start_header_id|>assistant<|end_header_id|>\n\n{{ msg.content }}<|eot_id|>"
    "{% endif %}"
    "{% endfor %}"
    "{% if add_generation_prompt %}<|start_header_id|>assistant<|end_header_id|>\n\n{% endif %}"
)

MISTRAL_TEMPLATE = (
    "{% for msg in messages %}"
    "{% if msg.role == 'system' %}"
    "[INST] {{ msg.content }} [/INST]"
    "{% elif msg.role == 'user' %}"
    "[INST] {{ msg.content }} [/INST]"
    "{% elif msg.role == 'assistant' %}"
    "{{ msg.content }}"
    "{% endif %}"
    "{% endfor %}"
)

TEMPLATES: Dict[str, str] = {
    "chatml": CHATML_TEMPLATE,
    "qwen": QWEN_TEMPLATE,
    "gemma": GEMMA_TEMPLATE,
    "llama3": LLAMA3_TEMPLATE,
    "mistral": MISTRAL_TEMPLATE,
}


# --- Jinja-lite renderer --------------------------------------------------

def _render_messages_direct(messages: List[ChatMessage], template_name: str,
                            add_generation_prompt: bool = True) -> str:
    """Render messages directly without Jinja (faster, no dependency)."""
    if template_name == "chatml" or template_name == "qwen":
        parts = []
        for msg in messages:
            parts.append(f"<|im_start|>{msg.role}\n{msg.content}<|im_end|>\n")
        if add_generation_prompt:
            parts.append("<|im_start|>assistant\n")
        return "".join(parts)

    elif template_name == "gemma":
        parts = []
        for msg in messages:
            if msg.role in ("system", "user"):
                parts.append(f"<start_of_turn>user\n{msg.content}<end_of_turn>\n")
            elif msg.role == "assistant":
                parts.append(f"<start_of_turn>model\n{msg.content}<end_of_turn>\n")
        if add_generation_prompt:
            parts.append("<start_of_turn>model\n")
        return "".join(parts)

    elif template_name == "llama3":
        parts = []
        for msg in messages:
            parts.append(f"<|start_header_id|>{msg.role}<|end_header_id|>\n\n{msg.content}<|eot_id|>")
        if add_generation_prompt:
            parts.append("<|start_header_id|>assistant<|end_header_id|>\n\n")
        return "".join(parts)

    elif template_name == "mistral":
        parts = []
        for msg in messages:
            if msg.role in ("system", "user"):
                parts.append(f"[INST] {msg.content} [/INST]")
            elif msg.role == "assistant":
                parts.append(msg.content)
        return "".join(parts)

    raise ChatTemplateError(f"Unknown template: {template_name}")


class ChatTemplateEngine:
    """Renders chat messages into model-specific prompt formats."""

    def __init__(self, template_name: str = "chatml"):
        if template_name not in TEMPLATES:
            raise ChatTemplateError(
                f"Unknown template {template_name!r}. Available: {list(TEMPLATES.keys())}"
            )
        self.template_name = template_name

    def render(self, messages: List[ChatMessage], add_generation_prompt: bool = True) -> str:
        """Render messages into the model's prompt format."""
        if not messages:
            return ""
        for msg in messages:
            if msg.role not in ("system", "user", "assistant"):
                raise ChatTemplateError(f"Invalid role: {msg.role!r}")
        return _render_messages_direct(messages, self.template_name, add_generation_prompt)

    def render_simple(self, system: Optional[str], user: str,
                     add_generation_prompt: bool = True) -> str:
        """Convenience: render a system + user message pair."""
        messages = []
        if system:
            messages.append(ChatMessage(role="system", content=system))
        messages.append(ChatMessage(role="user", content=user))
        return self.render(messages, add_generation_prompt)


def main() -> int:
    """Self-test all templates."""
    engine = ChatTemplateEngine("chatml")
    msgs = [
        ChatMessage(role="system", content="You are helpful."),
        ChatMessage(role="user", content="Hello!"),
    ]
    result = engine.render(msgs)
    assert "<|im_start|>system" in result
    assert "You are helpful." in result
    assert "<|im_start|>user" in result
    assert "Hello!" in result
    assert result.endswith("<|im_start|>assistant\n")

    # Test all templates
    for name in TEMPLATES:
        eng = ChatTemplateEngine(name)
        out = eng.render_simple("Be brief.", "Hi there")
        assert len(out) > 0, f"Template {name} produced empty output"

    # Test invalid role
    try:
        engine.render([ChatMessage(role="bogus", content="x")])
        raise AssertionError("Should have raised")
    except ChatTemplateError:
        pass

    print("SILICON-088 PASS: Chat template engine verified")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
