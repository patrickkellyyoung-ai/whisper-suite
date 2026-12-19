"""Render MCP tool-output content blocks into APEX chat-log entries (APEX2-063).

MCP ``tools/call`` results carry a ``content`` list of typed blocks: ``text``,
``image`` and ``audio`` (base64 ``data`` plus ``mimeType``) and ``resource``
(embedded text or base64 blob). This module converts those blocks into plain
chat-log entries that the APEX UI can show:

* text      -> escaped, length-capped text entry
* image     -> ``<img>`` data-URI entry, only for allow-listed image MIME types
* audio     -> ``<audio>`` data-URI entry, only for allow-listed audio MIME types
* resource  -> text preview, or a downloadable reference for binary blobs

Anything that is malformed, oversized, or of a disallowed type is replaced
by a visible placeholder entry rather than dropped, so the user can see that
the tool returned something the renderer refused.
"""

from __future__ import annotations

import base64
import binascii
import html
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

IMAGE_MIME_ALLOWLIST = frozenset({"image/png", "image/jpeg", "image/gif", "image/webp"})
AUDIO_MIME_ALLOWLIST = frozenset({"audio/mpeg", "audio/wav", "audio/ogg"})
DEFAULT_MAX_TEXT_CHARS = 20_000
DEFAULT_MAX_MEDIA_BYTES = 5 * 1024 * 1024


@dataclass(frozen=True)
class ChatEntry:
    kind: str  # "text" | "image" | "audio" | "file" | "notice"
    html: str
    source_type: str
    truncated: bool = False


def _notice(source_type: str, message: str) -> ChatEntry:
    return ChatEntry("notice", f'<div class="mcp-notice">{html.escape(message)}</div>', source_type)


def _decode_b64(data: Any, max_bytes: int) -> bytes:
    if not isinstance(data, str) or not data:
        raise ValueError("media data must be a non-empty base64 string")
    try:
        raw = base64.b64decode(data, validate=True)
    except (binascii.Error, ValueError) as exc:
        raise ValueError("media data is not valid base64") from exc
    if len(raw) > max_bytes:
        raise OverflowError(f"media is {len(raw)} bytes, over the {max_bytes} byte limit")
    return raw


def _render_text(text: str, max_chars: int, source_type: str) -> ChatEntry:
    truncated = len(text) > max_chars
    shown = text[:max_chars]
    body = html.escape(shown)
    if truncated:
        body += f'<div class="mcp-truncated">… truncated at {max_chars} characters</div>'
    return ChatEntry("text", f'<pre class="mcp-text">{body}</pre>', source_type, truncated)


def _render_media(
    mime: Any, data: Any, allow: frozenset[str], tag: str, kind: str, max_bytes: int
) -> ChatEntry:
    if not isinstance(mime, str) or mime not in allow:
        return _notice(f"{kind}:{mime!r}", f"{kind} type {mime!r} is not displayed")
    try:
        _decode_b64(data, max_bytes)
    except OverflowError as exc:
        return _notice(f"{kind}:{mime}", str(exc))
    except ValueError as exc:
        return _notice(f"{kind}:{mime}", str(exc))
    clean = "".join(ch for ch in data if ch.isalnum() or ch in "+/=")
    src = f"data:{mime};base64,{clean}"
    if tag == "img":
        markup = f'<img class="mcp-image" alt="tool output" src="{src}">'
    else:
        markup = f'<audio class="mcp-audio" controls src="{src}"></audio>'
    return ChatEntry(kind, markup, f"{kind}:{mime}")


def _render_resource(resource: Any, max_chars: int, max_bytes: int) -> ChatEntry:
    if not isinstance(resource, Mapping):
        return _notice("resource", "resource block is not an object")
    uri = resource.get("uri", "")
    mime = resource.get("mimeType", "application/octet-stream")
    label = html.escape(str(uri) or "(no uri)")
    if isinstance(resource.get("text"), str):
        entry = _render_text(resource["text"], max_chars, "resource:text")
        return ChatEntry("text", f'<div class="mcp-resource">{label}</div>' + entry.html,
                         "resource:text", entry.truncated)
    if isinstance(resource.get("blob"), str):
        try:
            raw = _decode_b64(resource["blob"], max_bytes)
        except (ValueError, OverflowError) as exc:
            return _notice("resource:blob", str(exc))
        size = len(raw)
        return ChatEntry(
            "file",
            f'<div class="mcp-resource">{label} ({html.escape(str(mime))}, {size} bytes)</div>',
            "resource:blob",
        )
    return _notice("resource", "resource has neither text nor blob")


def render_block(
    block: Mapping[str, Any],
    max_text_chars: int = DEFAULT_MAX_TEXT_CHARS,
    max_media_bytes: int = DEFAULT_MAX_MEDIA_BYTES,
) -> ChatEntry:
    """Turn one MCP content block into a chat entry."""
    if not isinstance(block, Mapping):
        return _notice("block", "content block is not an object")
    kind = block.get("type")
    if kind == "text":
        text = block.get("text")
        if not isinstance(text, str):
            return _notice("text", "text block has no string text")
        return _render_text(text, max_text_chars, "text")
    if kind == "image":
        return _render_media(block.get("mimeType"), block.get("data"),
                             IMAGE_MIME_ALLOWLIST, "img", "image", max_media_bytes)
    if kind == "audio":
        return _render_media(block.get("mimeType"), block.get("data"),
                             AUDIO_MIME_ALLOWLIST, "audio", "audio", max_media_bytes)
    if kind == "resource":
        return _render_resource(block.get("resource"), max_text_chars, max_media_bytes)
    return _notice(str(kind), f"unsupported content type {kind!r}")


def render_tool_result(
    result: Mapping[str, Any],
    max_text_chars: int = DEFAULT_MAX_TEXT_CHARS,
    max_media_bytes: int = DEFAULT_MAX_MEDIA_BYTES,
) -> list[ChatEntry]:
    """Render a ``tools/call`` result. Errors are flagged, never hidden."""
    if not isinstance(result, Mapping):
        return [_notice("result", "tool result is not an object")]
    blocks: Sequence[Any] = result.get("content") or []
    if not isinstance(blocks, list):
        return [_notice("result", "tool result content is not a list")]
    entries = [render_block(b, max_text_chars, max_media_bytes) for b in blocks]
    if result.get("isError"):
        entries.insert(0, _notice("result", "the tool reported an error"))
    return entries
