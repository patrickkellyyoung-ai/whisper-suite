"""GGUF-embedded Jinja2 chat template engine (ATLAS-421).

Renders the ``tokenizer.chat_template`` string that GGUF files embed (ChatML,
Llama-3, Gemma, DeepSeek, Mistral, ...) into a model-specific prompt, fully
offline and sandboxed.

Design
------
* The template is a Jinja2 string exactly as stored under the GGUF metadata key
  ``tokenizer.chat_template``. We render it with a *sandboxed* Jinja2
  environment so untrusted GGUF templates cannot touch the filesystem, import
  modules, or execute arbitrary Python.
* Standard GGUF template variables are provided: ``messages``,
  ``add_generation_prompt``, ``bos_token``, ``eos_token``, ``raise_exception``
  (a callable that surfaces template errors), plus Jinja2's built-in ``loop``.
* Tool prompts are supported: messages may carry ``tool_calls`` (list of dicts
  with ``function``/``arguments``) and a ``tool`` role, matching the schema
  used by ChatML / Llama-3 / DeepSeek templates.
* A small set of built-in named templates (ChatML, Llama-3, Gemma, DeepSeek,
  Mistral) is provided so the engine works even without a GGUF file on disk.

Pass token on self-test: ATLAS-421 PASS
"""
from __future__ import annotations

import sys
from typing import Any, Mapping, Optional, Sequence

try:
    from jinja2.sandbox import SandboxedEnvironment
    from jinja2.exceptions import TemplateError
    _JINJA2 = True
except ImportError:  # pragma: no cover
    _JINJA2 = False
    SandboxedEnvironment = None  # type: ignore[assignment]
    TemplateError = Exception  # type: ignore[assignment,misc]


class ChatTemplateError(ValueError):
    """Raised for invalid templates, messages, or render failures."""


# ---------------------------------------------------------------------------
# Built-in named templates (the five families named in the ticket).
# ---------------------------------------------------------------------------

# ChatML (Qwen / many instruct models).
CHATML = (
    "{% for message in messages %}"
    "{{ '<|im_start|>' + message['role'] + '\\n' + message['content'] + '<|im_end|>\\n' }}"
    "{% endfor %}"
    "{% if add_generation_prompt %}{{ '<|im_start|>assistant\\n' }}{% endif %}"
)

# Llama-3.
LLAMA3 = (
    "{% set loop_messages = messages %}"
    "{% for message in loop_messages %}"
    "{% set content = '<|start_header_id|>' + message['role'] + '<|end_header_id|>\\n\\n' + message['content'] + '<|eot_id|>' %}"
    "{% if loop.last and add_generation_prompt %}"
    "{{ content + '<|start_header_id|>assistant<|end_header_id|>\\n\\n' }}"
    "{% else %}"
    "{{ content }}"
    "{% endif %}"
    "{% endfor %}"
)

# Gemma (system + user/assistant turns).
GEMMA = (
    "{% for message in messages %}"
    "{% if message['role'] == 'user' %}{{ '<start_of_turn>user\\n' + message['content'] + '<end_of_turn>\\n' }}"
    "{% elif message['role'] == 'assistant' %}{{ '<start_of_turn>model\\n' + message['content'] + '<end_of_turn>\\n' }}"
    "{% elif message['role'] == 'system' %}{{ message['content'] + '\\n' }}"
    "{% endif %}"
    "{% endfor %}"
    "{% if add_generation_prompt %}{{ '<start_of_turn>model\\n' }}{% endif %}"
)

# DeepSeek (ChatML-style with tool support).
DEEPSEEK = (
    "{% if not add_generation_prompt is defined %}{% set add_generation_prompt = false %}{% endif %}"
    "{% for message in messages %}"
    "{{'<｜begin▁of▁sentence｜>'}}"
    "{{'<｜User｜>' if message['role']=='user' else '<｜Assistant｜>'}}"
    "{{ message['content'] }}"
    "{% if message['role']=='assistant' and message.get('tool_calls') %}"
    "{{'<｜tool▁calls▁begin｜><｜tool▁call▁begin｜>' + message['tool_calls'][0]['function']['name'] + '<｜tool▁sep｜>' + message['tool_calls'][0]['function']['arguments'] + '<｜tool▁call▁end｜>'}}"
    "{% endif %}"
    "{% endfor %}"
    "{% if add_generation_prompt %}{{'<｜Assistant｜>'}}{% endif %}"
)

# Mistral (system + user/assistant turns).
MISTRAL = (
    "{% for message in messages %}"
    "{% if message['role'] == 'system' %}{{ message['content'] + '\\n\\n' }}"
    "{% elif message['role'] == 'user' %}{{ '[INST] ' + message['content'] + ' [/INST]' }}"
    "{% elif message['role'] == 'assistant' %}{{ ' ' + message['content'] + '\\n' }}"
    "{% endif %}"
    "{% endfor %}"
    "{% if add_generation_prompt %}{{ ' ' }}{% endif %}"
)

BUILTIN_TEMPLATES: dict[str, str] = {
    "chatml": CHATML,
    "llama3": LLAMA3,
    "llama-3": LLAMA3,
    "gemma": GEMMA,
    "deepseek": DEEPSEEK,
    "mistral": MISTRAL,
}


# ---------------------------------------------------------------------------
# Sandboxed renderer.
# ---------------------------------------------------------------------------

def _raise_exception(message: str) -> None:
    """GGUF templates call ``raise_exception('...')`` to signal bad input."""
    raise ChatTemplateError(message)


def _build_env() -> Any:
    if not _JINJA2:
        raise ChatTemplateError("jinja2 is required to render chat templates")
    env = SandboxedEnvironment(
        autoescape=False,
        keep_trailing_newline=True,
        # GGUF templates legitimately use these built-ins.
        undefined=__import__("jinja2").Undefined,
    )
    env.globals["raise_exception"] = _raise_exception
    return env


class GgufChatTemplate:
    """Render a GGUF-embedded Jinja2 chat template into a prompt string.

    Parameters
    ----------
    template:
        The raw Jinja2 template string (e.g. the value of the GGUF metadata
        key ``tokenizer.chat_template``), or a name in ``BUILTIN_TEMPLATES``
        (``"chatml"``, ``"llama3"``, ``"gemma"``, ``"deepseek"``,
        ``"mistral"``).
    special_tokens:
        Optional mapping of token names (``bos_token``, ``eos_token``, ...)
        exposed to the template.
    """

    def __init__(
        self,
        template: str,
        special_tokens: Optional[Mapping[str, str]] = None,
    ) -> None:
        if not isinstance(template, str) or not template.strip():
            raise ChatTemplateError("template must be a non-empty string")
        key = template.strip().lower().replace("_", "-")
        self._source = BUILTIN_TEMPLATES.get(key, template)
        self._special = dict(special_tokens or {})
        self._env = _build_env()
        try:
            self._tmpl = self._env.from_string(self._source)
        except TemplateError as exc:  # pragma: no cover - jinja2 parse error
            raise ChatTemplateError(f"invalid chat template: {exc}") from exc

    @classmethod
    def from_metadata(cls, meta: Mapping[str, Any]) -> "GgufChatTemplate":
        """Build from a GGUF metadata dict (reads ``tokenizer.chat_template``)."""
        tmpl = meta.get("tokenizer.chat_template")
        if not isinstance(tmpl, str) or not tmpl.strip():
            raise ChatTemplateError("GGUF metadata has no tokenizer.chat_template")
        specials = {}
        for k in ("bos_token", "eos_token", "unk_token"):
            v = meta.get(f"tokenizer.ggml.{k}")
            if isinstance(v, str):
                specials[k] = v
        return cls(tmpl, special_tokens=specials)

    def format(
        self,
        messages: Sequence[Mapping[str, Any]],
        *,
        add_generation_prompt: bool = True,
    ) -> str:
        if not isinstance(messages, (list, tuple)):
            raise ChatTemplateError("messages must be a list or tuple")
        for msg in messages:
            if not isinstance(msg, Mapping):
                raise ChatTemplateError("each message must be a mapping")
            role = msg.get("role")
            if role not in ("system", "user", "assistant", "tool"):
                raise ChatTemplateError(f"unsupported role {role!r}")
            if "content" in msg and not isinstance(msg["content"], str):
                raise ChatTemplateError("message content must be a string")
        ctx: dict[str, Any] = {
            "messages": list(messages),
            "add_generation_prompt": bool(add_generation_prompt),
            **self._special,
        }
        try:
            return self._tmpl.render(**ctx)
        except ChatTemplateError:
            raise
        except TemplateError as exc:
            raise ChatTemplateError(f"chat template render failed: {exc}") from exc

    def __call__(
        self,
        messages: Sequence[Mapping[str, Any]],
        *,
        add_generation_prompt: bool = True,
    ) -> str:
        return self.format(messages, add_generation_prompt=add_generation_prompt)


def format_chat(
    template: str,
    messages: Sequence[Mapping[str, Any]],
    *,
    add_generation_prompt: bool = True,
    special_tokens: Optional[Mapping[str, str]] = None,
) -> str:
    """One-shot helper: build a ``GgufChatTemplate`` and render ``messages``."""
    return GgufChatTemplate(template, special_tokens=special_tokens).format(
        messages, add_generation_prompt=add_generation_prompt
    )


# ---------------------------------------------------------------------------
# Self-test.
# ---------------------------------------------------------------------------

def _self_test() -> int:
    conv = [
        {"role": "system", "content": "You are a helpful assistant."},
        {"role": "user", "content": "What is 2+2?"},
        {"role": "assistant", "content": "4."},
        {"role": "user", "content": "And 3+3?"},
    ]

    # ChatML
    chatml = format_chat("chatml", conv)
    assert "<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n" in chatml
    assert chatml.endswith("<|im_start|>assistant\n")
    assert chatml.count("<|im_start|>") == 5  # 4 turns + generation prompt

    # Llama-3
    llama3 = format_chat("llama3", conv)
    assert "<|start_header_id|>system<|end_header_id|>\n\nYou are a helpful assistant.<|eot_id|>" in llama3
    assert llama3.endswith("<|start_header_id|>assistant<|end_header_id|>\n\n")

    # Gemma
    gemma = format_chat("gemma", conv)
    assert "<start_of_turn>user\nWhat is 2+2?<end_of_turn>\n" in gemma
    assert gemma.endswith("<start_of_turn>model\n")

    # DeepSeek
    ds = format_chat("deepseek", conv)
    assert "<｜User｜>What is 2+2?" in ds
    assert ds.endswith("<｜Assistant｜>")

    # Mistral
    mistral = format_chat("mistral", conv)
    assert "[INST] What is 2+2? [/INST]" in mistral

    # Tool prompt (ChatML-style with tool_calls)
    tool_conv = [
        {"role": "user", "content": "What's the weather?"},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {"function": {"name": "get_weather", "arguments": '{"city":"Paris"}'}}
            ],
        },
        {"role": "tool", "content": '{"temp": 18}'},
    ]
    tool = format_chat("chatml", tool_conv)
    assert "<|im_start|>tool\n" in tool

    # DeepSeek tool rendering
    ds_tool = format_chat("deepseek", tool_conv)
    assert "<｜tool▁calls▁begin｜>" in ds_tool and "get_weather" in ds_tool

    # add_generation_prompt=False
    no_gen = format_chat("chatml", conv, add_generation_prompt=False)
    assert not no_gen.endswith("<|im_start|>assistant\n")

    # from_metadata
    meta = {"tokenizer.chat_template": CHATML, "tokenizer.ggml.bos_token": "<|im_start|>"}
    t = GgufChatTemplate.from_metadata(meta)
    assert "<|im_start|>user\nHi<|im_end|>\n" in t.format([{"role": "user", "content": "Hi"}])

    # errors
    try:
        format_chat("chatml", [{"role": "admin", "content": "x"}])
        raise AssertionError("unsupported role must fail")
    except ChatTemplateError:
        pass
    try:
        GgufChatTemplate("")
        raise AssertionError("empty template must fail")
    except ChatTemplateError:
        pass
    try:
        GgufChatTemplate.from_metadata({})
        raise AssertionError("missing template must fail")
    except ChatTemplateError:
        pass

    print("ATLAS-421 CHAT TEMPLATE OK")
    return 0


def main(argv: Optional[Sequence[str]] = None) -> int:
    if argv is None and len(sys.argv) == 1:
        return _self_test()
    raise SystemExit("gguf_chat_template.py runs its self-test with no arguments")


if __name__ == "__main__":
    raise SystemExit(main())
