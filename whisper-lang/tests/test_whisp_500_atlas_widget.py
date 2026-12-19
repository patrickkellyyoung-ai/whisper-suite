"""WHISP-500 acceptance: model picker rendering + SSE streaming parse."""
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from whisper_lang.web.atlas_widget import (  # noqa: E402
    AtlasChatConfig, AtlasChatError, collect_chat, parse_sse_stream,
    render_model_options, render_page, render_widget, stream_chat,
)


def _sse(chunks_text):
    for chunk in chunks_text:
        yield chunk.encode("utf-8")


def test_parse_sse_deltas_and_done():
    chunks = [
        'data: {"choices":[{"delta":{"content":"Hel"}}]}\n',
        'data: {"choices":[{"delta":{"content":"lo"}}]}\n\n',
        "data: [DONE]\n",
        'data: {"choices":[{"delta":{"content":"late"}}]}\n',
    ]
    assert list(parse_sse_stream(_sse(chunks))) == ["Hel", "lo"]


def test_parse_sse_split_midline_and_malformed():
    payload = '{"choices":[{"delta":{"content":"joined"}}]}'
    chunks = [f"data: {payload[:20]}", f"{payload[20:]}\n",
              "garbage line\n", "data: not-json\n"]
    assert list(parse_sse_stream(_sse(chunks))) == ["joined"]


def test_parse_message_and_text_forms():
    chunks = ['data: {"choices":[{"message":{"content":"full"}}]}\n',
              '{"choices":[{"text":" tail"}]}\n']
    assert list(parse_sse_stream(_sse(chunks))) == ["full", " tail"]


class FakeResponse:
    def __init__(self, chunks):
        self._chunks = chunks

    def __enter__(self):
        return iter(self._chunks)

    def __exit__(self, *exc):
        return False


def test_stream_chat_with_fake_opener():
    seen = {}

    def opener(url, data, timeout=None):
        seen["url"] = url
        seen["payload"] = json.loads(data.decode("utf-8"))
        return FakeResponse([
            b'data: {"choices":[{"delta":{"content":"A"}}]}\n',
            b'data: {"choices":[{"delta":{"content":"B"}}]}\n',
            b"data: [DONE]\n",
        ])

    deltas = list(stream_chat("http://atlas.test:11435/", "model-x",
                              [{"role": "user", "content": "hi"}],
                              opener=opener))
    assert deltas == ["A", "B"]
    assert seen["url"] == "http://atlas.test:11435/v1/chat/completions"
    assert seen["payload"]["model"] == "model-x"
    assert seen["payload"]["stream"] is True
    assert collect_chat("http://x", "m", [], opener=opener) == "AB"
    with pytest.raises(AtlasChatError):
        list(stream_chat("http://x", "", []))


def test_render_model_options_escapes_and_selects():
    html_out = render_model_options(
        [{"name": "llama-3"}, {"id": "evil<script>"}, "plain"], selected="llama-3")
    assert '<option value="llama-3" selected>llama-3</option>' in html_out
    assert "evil<script>" not in html_out
    assert "&lt;script&gt;" in html_out
    assert '<option value="plain">plain</option>' in html_out


def test_render_widget_structure_and_safety():
    widget = render_widget(
        AtlasChatConfig(base_url="http://127.0.0.1:11435", title="My Chat"),
        models=[{"name": "m1"}, {"name": "m2"}], selected_model="m2")
    assert 'id="atlas-model"' in widget and 'id="atlas-log"' in widget
    assert 'id="atlas-input"' in widget and "My Chat" in widget
    assert 'value="m2" selected' in widget
    assert "/api/models" in widget and "/v1/chat/completions" in widget
    assert "ReadableStream" not in widget  # getReader API used instead
    assert "getReader()" in widget
    assert "textContent" in widget  # model output inserted safely
    assert "stream: true" in widget
    evil = render_widget(AtlasChatConfig(title="<script>x</script>"))
    assert "<script>x</script>" not in evil or evil.count("<script>") == 1


def test_render_page_is_full_document():
    page = render_page(AtlasChatConfig(title="T"), models=[{"name": "m"}])
    assert page.startswith("<!DOCTYPE html>")
    assert "<title>T</title>" in page and "atlas-chat" in page
    assert page.rstrip().endswith("</html>")


if __name__ == "__main__":
    rc = pytest.main([__file__, "-v"])
    if rc == 0:
        print("PASS: SSE deltas parsed (split/malformed safe); picker escapes; widget streams")
        print("WHISP-500 PASS: ATLAS model picker & streaming chat component (`web.atlas_chat`)")
    raise SystemExit(rc)
