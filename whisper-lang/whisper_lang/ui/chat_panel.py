"""WHISP-543: ui.chat_panel - streaming chat panel with markdown rendering.

A reactive chat component built on ``std.ui`` + ``ui.state``:

>>> panel = ChatPanel(title="Assistant")
... stream = panel.start_stream()
... stream.push("Hello **wor"); stream.push("ld**")
... stream.finish()
... panel.send("hi", responder=lambda prompt: iter(["Sure", " thing"]))

Streaming tokens append to a live assistant message; every push
re-renders through the reconciler (``panel.patches`` counts them).
Message bodies render through a dependency-free markdown-lite
parser: headings, bullet lists, fenced code, paragraphs, and inline
**bold**, *italic*, ``code`` and safe-scheme links.  All text is
escaped; ``javascript:`` links degrade to plain text.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Callable, Iterable, Optional

from whisper_lang.ui.core import VNode, h
from whisper_lang.ui.reactive import State, mount, state

__all__ = ["ChatPanel", "Message", "StreamHandle", "markdown_to_vnode",
           "render_message"]

ROLES = ("user", "assistant", "system")
_CURSOR = "▌"


@dataclass
class Message:
    role: str
    content: str
    streaming: bool = False

    def to_dict(self) -> dict:
        return {"role": self.role, "content": self.content,
                "streaming": self.streaming}


# --------------------------------------------------------------------------
# markdown-lite -> VNode
# --------------------------------------------------------------------------
_INLINE_RE = re.compile(
    r"(\*\*.+?\*\*|\*[^*\n]+?\*|`[^`\n]+`|\[[^\]]+\]\([^)\s]+\))", re.S)
_LINK_RE = re.compile(r"^\[([^\]]+)\]\(([^)\s]+)\)$")
_SAFE_SCHEMES = ("http://", "https://", "mailto:")


def _inline(text: str) -> list:
    out: list = []
    for part in _INLINE_RE.split(text):
        if not part:
            continue
        if part.startswith("**") and part.endswith("**") and len(part) > 4:
            out.append(h("strong", None, *_inline(part[2:-2])))
        elif part.startswith("*") and part.endswith("*") and len(part) > 2:
            out.append(h("em", None, *_inline(part[1:-1])))
        elif part.startswith("`") and part.endswith("`"):
            out.append(h("code", None, part[1:-1]))
        elif part.startswith("["):
            m = _LINK_RE.match(part)
            if m and m.group(2).lower().startswith(_SAFE_SCHEMES):
                out.append(h("a", {"href": m.group(2)}, m.group(1)))
            elif m:
                out.append(m.group(1))  # unsafe scheme: plain label text
            else:
                out.append(part)
        else:
            out.append(part)
    return out


def markdown_to_vnode(md: str) -> list:
    """Parse markdown-lite text into a list of block VNodes."""
    blocks: list = []
    lines = (md or "").splitlines()
    i = 0
    while i < len(lines):
        line = lines[i]
        if not line.strip():
            i += 1
            continue
        if line.startswith("```"):
            code_lines = []
            i += 1
            while i < len(lines) and not lines[i].startswith("```"):
                code_lines.append(lines[i])
                i += 1
            i += 1  # closing fence (or EOF)
            blocks.append(h("pre", None, h("code", None, "\n".join(code_lines))))
            continue
        m = re.match(r"^(#{1,6})\s+(.*)$", line)
        if m:
            blocks.append(h(f"h{len(m.group(1))}", None, *_inline(m.group(2).strip())))
            i += 1
            continue
        if re.match(r"^\s*[-*]\s+", line):
            items = []
            while i < len(lines) and re.match(r"^\s*[-*]\s+", lines[i]):
                item_text = re.sub(r"^\s*[-*]\s+", "", lines[i])
                items.append(h("li", None, *_inline(item_text)))
                i += 1
            blocks.append(h("ul", None, *items))
            continue
        para = [line.strip()]
        i += 1
        while i < len(lines) and lines[i].strip() and \
                not lines[i].startswith("```") and \
                not re.match(r"^(#{1,6})\s+", lines[i]) and \
                not re.match(r"^\s*[-*]\s+", lines[i]):
            para.append(lines[i].strip())
            i += 1
        blocks.append(h("p", None, *_inline(" ".join(para))))
    return blocks


def render_message(msg: Message) -> VNode:
    body = markdown_to_vnode(msg.content)
    if msg.streaming:
        body = body + [h("span", {"className": "cursor"}, _CURSOR)]
    return h("div", {"className": f"msg msg-{msg.role}", "data-role": msg.role},
             h("div", {"className": "msg-role"}, msg.role),
             h("div", {"className": "msg-body"}, *body))


# --------------------------------------------------------------------------
# streaming handle + panel
# --------------------------------------------------------------------------
class StreamHandle:
    def __init__(self, panel: "ChatPanel", message: Message):
        self._panel = panel
        self.message = message
        self._finished = False

    @property
    def text(self) -> str:
        return self.message.content

    def push(self, token: str) -> str:
        if self._finished:
            raise RuntimeError("cannot push to a finished stream")
        self.message.content += str(token)
        self._panel._bump()
        return self.message.content

    def push_many(self, tokens: Iterable[str]) -> str:
        for tok in tokens:
            self.push(tok)
        return self.message.content

    def finish(self) -> Message:
        if not self._finished:
            self._finished = True
            self.message.streaming = False
            self._panel._bump()
        return self.message


class ChatPanel:
    """Reactive chat panel: messages + live streaming + markdown."""

    def __init__(self, title: str = "Chat", placeholder: str = "Type a message…"):
        self.title = title
        self.placeholder = placeholder
        self._messages: list = []
        self._version: State = state(0)
        self._app = mount(self._render_tree)

    # -- internal render --
    def _bump(self):
        self._version.set(self._version.get() + 1)

    def _render_tree(self) -> VNode:
        self._version.get()  # tracked dependency: re-render on any change
        msgs = [render_message(m) for m in self._messages]
        if not self._messages:
            msgs = [h("div", {"className": "chat-empty"}, self.placeholder)]
        return h("div", {"className": "chat-panel"},
                 h("div", {"className": "chat-title"}, self.title),
                 h("div", {"className": "chat-messages"}, *msgs))

    # -- public API --
    @property
    def patches(self) -> list:
        return self._app.patches_log

    def messages(self) -> list:
        return list(self._messages)

    def html(self) -> str:
        return self._app.html()

    @property
    def tree(self) -> VNode:
        return self._app.tree

    def add_message(self, role: str, content: str) -> Message:
        if role not in ROLES:
            raise ValueError(f"role must be one of {ROLES}, got {role!r}")
        msg = Message(role, str(content), streaming=False)
        self._messages.append(msg)
        self._bump()
        return msg

    def start_stream(self, role: str = "assistant") -> StreamHandle:
        if role not in ROLES:
            raise ValueError(f"role must be one of {ROLES}, got {role!r}")
        msg = Message(role, "", streaming=True)
        self._messages.append(msg)
        self._bump()
        return StreamHandle(self, msg)

    def send(self, text: str, responder: Optional[Callable] = None) -> Optional[Message]:
        """Append a user message; if `responder` is given, stream its reply.

        `responder` receives the user text and returns an iterable of
        tokens (or a plain string, treated as one token).
        """
        if not isinstance(text, str) or not text.strip():
            raise ValueError("cannot send an empty message")
        self.add_message("user", text)
        if responder is None:
            return None
        reply = responder(text)
        stream = self.start_stream("assistant")
        if isinstance(reply, str):
            stream.push(reply)
        else:
            stream.push_many(reply)
        return stream.finish()

    def clear(self) -> None:
        self._messages.clear()
        self._bump()

    def dispose(self) -> None:
        self._app.dispose()
