"""SILICON-088: Jinja-lite Chat Template Engine.

Validates template rendering with mock messages.
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from atlas.silicon.chat_templates import (
    ChatTemplateEngine, ChatTemplateError, ChatMessage, TEMPLATES
)


def test_template_chatml():
    engine = ChatTemplateEngine("chatml")
    msgs = [
        ChatMessage(role="system", content="You are helpful."),
        ChatMessage(role="user", content="Hello!"),
    ]
    result = engine.render(msgs)
    assert "system" in result
    assert "You are helpful." in result
    assert "user" in result
    assert "Hello!" in result
    assert result.endswith("assistant\n")


def test_template_qwen():
    engine = ChatTemplateEngine("qwen")
    msgs = [
        ChatMessage(role="system", content="You are helpful."),
        ChatMessage(role="user", content="Hello!"),
    ]
    result = engine.render(msgs)
    assert "system" in result
    assert "Hello!" in result


def test_template_gemma():
    engine = ChatTemplateEngine("gemma")
    msgs = [
        ChatMessage(role="user", content="Hello!"),
    ]
    result = engine.render(msgs)
    assert "user" in result
    assert "Hello!" in result


def test_template_llama3():
    engine = ChatTemplateEngine("llama3")
    msgs = [
        ChatMessage(role="user", content="Hello!"),
    ]
    result = engine.render(msgs)
    assert "system" not in result  # llama3 doesn't have system messages in this simple test
    assert "Hello!" in result


def test_template_mistral():
    engine = ChatTemplateEngine("mistral")
    msgs = [
        ChatMessage(role="user", content="Hello!"),
    ]
    result = engine.render(msgs)
    assert "Hello!" in result


def test_invalid_role():
    engine = ChatTemplateEngine("chatml")
    try:
        engine.render([ChatMessage(role="bogus", content="x")])
        raise AssertionError("Should have raised")
    except ChatTemplateError:
        pass


def test_render_simple():
    engine = ChatTemplateEngine("chatml")
    result = engine.render_simple("Be brief.", "Hi there")
    assert "Be brief." in result
    assert "Hi there" in result


def test_all_templates():
    for name in TEMPLATES:
        engine = ChatTemplateEngine(name)
        out = engine.render_simple("Be brief.", "Hi there")
        assert len(out) > 0, f"Template {name} produced empty output"


if __name__ == "__main__":
    test_template_chatml()
    test_template_qwen()
    test_template_gemma()
    test_template_llama3()
    test_template_mistral()
    test_invalid_role()
    test_render_simple()
    test_all_templates()
    print("SILICON-088 PASS: Chat template engine verified")

