"""WHISP-543 acceptance: ui.chat_panel streaming + markdown.

Run: python tests/v04/test_whisp_543_chat_panel.py
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from whisper_lang.ui.chat_panel import ChatPanel, markdown_to_vnode  # noqa: E402
from whisper_lang.ui.core import render_html  # noqa: E402


def md_html(md):
    return "".join(render_html(b) for b in markdown_to_vnode(md))


def test_markdown_blocks():
    out = md_html("# Title\n\nSome **bold** and *italic* and `code`.\n\n- one\n- two\n")
    assert "<h1>Title</h1>" in out
    assert "<strong>bold</strong>" in out and "<em>italic</em>" in out
    assert "<code>code</code>" in out
    assert "<ul><li>one</li><li>two</li></ul>" in out
    fence = md_html("```\n**not bold**\nx < y\n```")
    assert "<pre><code>**not bold**\nx &lt; y</code></pre>" in fence


def test_markdown_links_and_safety():
    out = md_html("see [docs](https://example.com/a) now")
    assert '<a href="https://example.com/a">docs</a>' in out
    evil = md_html("[click](javascript:alert(1))")
    assert "javascript:" not in evil and "<a " not in evil
    assert "click" in evil
    script = md_html("<script>alert(1)</script>")
    assert "<script>alert" not in script and "&lt;script&gt;" in script


def test_markdown_paragraph_joining():
    out = md_html("line one\nline two\n\nnext para")
    assert "<p>line one line two</p>" in out and "<p>next para</p>" in out


def test_panel_render_roles_and_empty():
    p = ChatPanel(title="Support")
    assert "Support" in p.html() and "Type a message" in p.html()
    p.add_message("user", "hello **there**")
    p.add_message("assistant", "hi!")
    html = p.html()
    assert 'msg-user' in html and 'msg-assistant' in html
    assert "<strong>there</strong>" in html
    assert [m.role for m in p.messages()] == ["user", "assistant"]
    p.dispose()


def test_streaming_tokens_live_update():
    p = ChatPanel()
    stream = p.start_stream()
    assert stream.text == ""
    assert "cursor" in p.html()
    stream.push("Hello ")
    assert "Hello" in p.html() and "cursor" in p.html()
    stream.push_many(["wor", "ld"])
    assert stream.text == "Hello world" and "Hello world" in p.html()
    patches_before = len(p.patches)
    msg = stream.finish()
    assert msg.streaming is False and "cursor" not in p.html()
    assert len(p.patches) > patches_before
    try:
        stream.push("late")
    except RuntimeError:
        pass
    else:
        raise AssertionError("expected RuntimeError pushing to finished stream")
    p.dispose()


def test_send_with_generator_responder():
    p = ChatPanel()
    def responder(prompt):
        assert prompt == "ping"
        yield "po"
        yield "ng"
    reply = p.send("ping", responder=responder)
    assert reply is not None and reply.role == "assistant"
    assert reply.content == "pong" and reply.streaming is False
    assert [m.role for m in p.messages()] == ["user", "assistant"]
    assert "pong" in p.html()
    p.dispose()


def test_send_string_responder_and_none():
    p = ChatPanel()
    reply = p.send("hi", responder=lambda q: "one shot")
    assert reply.content == "one shot"
    assert p.send("silent") is None
    assert [m.content for m in p.messages()] == ["hi", "one shot", "silent"]
    p.dispose()


def test_validation_and_clear():
    p = ChatPanel()
    for fn in (
        lambda: p.add_message("robot", "x"),
        lambda: p.start_stream("robot"),
        lambda: p.send("   "),
        lambda: p.send(""),
    ):
        try:
            fn()
        except ValueError:
            pass
        else:
            raise AssertionError("expected ValueError")
    p.add_message("user", "x")
    p.clear()
    assert p.messages() == [] and "Type a message" in p.html()
    p.dispose()


def test_markdown_inside_streamed_message():
    p = ChatPanel()
    s = p.start_stream()
    s.push_many(["# Head\n\n", "done **yes**"])
    html = p.html()
    assert "<h1>Head</h1>" in html and "<strong>yes</strong>" in html
    s.finish()
    p.dispose()


def main() -> int:
    tests = [v for k, v in sorted(globals().items())
             if k.startswith("test_") and callable(v)]
    for t in tests:
        t()
        print(f"  ok {t.__name__}")
    print(f"WHISP-543 PASS: ui.chat_panel ({len(tests)} tests) - streaming + markdown")
    print("WHISP543_CHAT_PANEL_OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
