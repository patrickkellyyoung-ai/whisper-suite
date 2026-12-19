"""Built-in streaming AI Chat widget (web.chat(on_message)) for Whisper web apps."""
from __future__ import annotations

import html
from typing import Callable, Iterator


class ChatWidget:
    """Streaming AI chat widget maintaining conversation history and token streaming."""

    def __init__(
        self,
        on_message: Callable[[str, list[dict[str, str]]], Iterator[str] | str],
        widget_id: str = "wh-chat",
        placeholder: str = "Ask Whisper...",
    ) -> None:
        self.on_message = on_message
        self.widget_id = widget_id
        self.placeholder = placeholder
        self.history: list[dict[str, str]] = []

    def send_message(self, user_text: str) -> Iterator[str]:
        """Append user message, invoke on_message, stream assistant chunks, and record reply."""
        self.history.append({"role": "user", "content": user_text})
        res = self.on_message(user_text, list(self.history))
        chunks: list[str] = []
        if isinstance(res, str):
            chunks.append(res)
            yield res
        else:
            for tok in res:
                chunks.append(tok)
                yield tok
        self.history.append({"role": "assistant", "content": "".join(chunks)})

    def render_html(self) -> str:
        """Render the chat container and current message history as HTML."""
        esc_id = html.escape(self.widget_id, quote=True)
        esc_ph = html.escape(self.placeholder, quote=True)
        items = []
        for msg in self.history:
            role = html.escape(msg["role"], quote=True)
            content = html.escape(msg["content"])
            items.append(f'<div class="wh-msg wh-msg-{role}" data-role="{role}">{content}</div>')
        return (
            f'<section id="{esc_id}" data-wh-widget="chat">'
            f'<div class="wh-chat-log">{"".join(items)}</div>'
            f'<form class="wh-chat-form"><input type="text" placeholder="{esc_ph}" />'
            f'<button type="submit">Send</button></form></section>'
        )


def main() -> int:
    def _echo_stream(prompt: str, _hist: list[dict[str, str]]) -> Iterator[str]:
        yield "Echo: "
        yield prompt

    chat = ChatWidget(_echo_stream)
    streamed = list(chat.send_message("hello"))
    assert streamed == ["Echo: ", "hello"]
    assert len(chat.history) == 2
    assert chat.history[1]["content"] == "Echo: hello"
    rendered = chat.render_html()
    assert 'data-wh-widget="chat"' in rendered and "Echo: hello" in rendered
    print("WHISP_477_PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
