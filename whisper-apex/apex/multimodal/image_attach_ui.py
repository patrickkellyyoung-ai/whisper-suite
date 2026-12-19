"""Clipboard paste & drag-and-drop image attachments for APEX Studio (APEX2-097-R2).

Flow:
  * Paste handler takes image bytes from ``ClipboardEvent.clipboardData``.
  * Drop handler takes bytes from ``DataTransfer.files`` (multiple allowed).
  * ``sniff_image`` validates magic bytes and extracts MIME + pixel dimensions
    (PNG / JPEG / GIF / WEBP) with no external dependencies.
  * ``AttachmentTray`` enforces per-file size, total tray size, max count and
    SHA-256 de-duplication, assigns stable ids, and exposes ``items`` for the
    chat composer.
  * ``render_css`` / ``render_js`` / ``render_component`` draw the thumbnail
    strip with remove buttons; every label is HTML-escaped.
"""

from __future__ import annotations

import base64
import hashlib
import html
import re
from dataclasses import dataclass
from typing import Iterable, List, Optional

TOKEN = "APEX2-097-R2_OK"

MAX_FILE_BYTES = 10 * 1024 * 1024
MAX_TRAY_BYTES = 30 * 1024 * 1024
MAX_ATTACHMENTS = 8
MAX_LABEL_CHARS = 80

_SAFE_NAME = re.compile(r"[^A-Za-z0-9._ -]+")


class AttachmentError(Exception):
    """Raised when pasted/dropped data is not an acceptable image."""


@dataclass(frozen=True)
class ImageInfo:
    mime: str
    ext: str
    width: int
    height: int


def _u16be(data: bytes, offset: int) -> int:
    return int.from_bytes(data[offset:offset + 2], "big")


def _u16le(data: bytes, offset: int) -> int:
    return int.from_bytes(data[offset:offset + 2], "little")


def _parse_png(data: bytes) -> ImageInfo:
    if len(data) < 24 or data[:8] != b"\x89PNG\r\n\x1a\n":
        raise AttachmentError("invalid PNG header")
    if data[12:16] != b"IHDR":
        raise AttachmentError("PNG missing IHDR chunk")
    width = int.from_bytes(data[16:20], "big")
    height = int.from_bytes(data[20:24], "big")
    if width <= 0 or height <= 0:
        raise AttachmentError("PNG has zero dimensions")
    return ImageInfo("image/png", "png", width, height)


def _parse_jpeg(data: bytes) -> ImageInfo:
    if len(data) < 4 or data[:2] != b"\xff\xd8":
        raise AttachmentError("invalid JPEG header")
    pos = 2
    while pos + 4 <= len(data):
        if data[pos] != 0xFF:
            pos += 1
            continue
        marker = data[pos + 1]
        if marker in (0xD8, 0x01) or 0xD0 <= marker <= 0xD7:
            pos += 2
            continue
        if marker == 0xD9:
            break
        seg_len = _u16be(data, pos + 2)
        if seg_len < 2 or pos + 2 + seg_len > len(data):
            raise AttachmentError("truncated JPEG segment")
        is_sof = 0xC0 <= marker <= 0xCF and marker not in (0xC4, 0xC8, 0xCC)
        if is_sof:
            if seg_len < 7:
                raise AttachmentError("truncated JPEG frame header")
            height = _u16be(data, pos + 5)
            width = _u16be(data, pos + 7)
            if width <= 0 or height <= 0:
                raise AttachmentError("JPEG has zero dimensions")
            return ImageInfo("image/jpeg", "jpg", width, height)
        pos += 2 + seg_len
    raise AttachmentError("JPEG has no frame header")


def _parse_gif(data: bytes) -> ImageInfo:
    if len(data) < 10 or data[:6] not in (b"GIF87a", b"GIF89a"):
        raise AttachmentError("invalid GIF header")
    width = _u16le(data, 6)
    height = _u16le(data, 8)
    if width <= 0 or height <= 0:
        raise AttachmentError("GIF has zero dimensions")
    return ImageInfo("image/gif", "gif", width, height)


def _parse_webp(data: bytes) -> ImageInfo:
    if len(data) < 16 or data[:4] != b"RIFF" or data[8:12] != b"WEBP":
        raise AttachmentError("invalid WEBP header")
    chunk = data[12:16]
    if chunk == b"VP8X":
        if len(data) < 30:
            raise AttachmentError("truncated WEBP VP8X header")
        width = 1 + int.from_bytes(data[24:27], "little")
        height = 1 + int.from_bytes(data[27:30], "little")
        return ImageInfo("image/webp", "webp", width, height)
    if chunk == b"VP8L":
        if len(data) < 25 or data[20] != 0x2F:
            raise AttachmentError("invalid WEBP VP8L header")
        bits = int.from_bytes(data[21:25], "little")
        width = (bits & 0x3FFF) + 1
        height = ((bits >> 14) & 0x3FFF) + 1
        return ImageInfo("image/webp", "webp", width, height)
    if chunk == b"VP8 ":
        if len(data) < 30 or data[23:26] != b"\x9d\x01\x2a":
            raise AttachmentError("invalid WEBP VP8 header")
        width = _u16le(data, 26) & 0x3FFF
        height = _u16le(data, 28) & 0x3FFF
        if width <= 0 or height <= 0:
            raise AttachmentError("WEBP has zero dimensions")
        return ImageInfo("image/webp", "webp", width, height)
    raise AttachmentError(f"unsupported WEBP chunk: {chunk!r}")


def sniff_image(data: bytes) -> ImageInfo:
    """Identify image type and dimensions from magic bytes."""
    if not isinstance(data, (bytes, bytearray)) or not data:
        raise AttachmentError("image data is empty")
    if data[:8] == b"\x89PNG\r\n\x1a\n":
        return _parse_png(data)
    if data[:2] == b"\xff\xd8":
        return _parse_jpeg(data)
    if data[:6] in (b"GIF87a", b"GIF89a"):
        return _parse_gif(data)
    if data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return _parse_webp(data)
    raise AttachmentError("unsupported image type (expected PNG, JPEG, GIF or WEBP)")


def sanitize_filename(name: Optional[str], ext: str) -> str:
    """Keep a short, display-safe filename; fall back to ``image.<ext>``."""
    raw = (name or "").replace("\\", "/").split("/")[-1].strip()
    raw = _SAFE_NAME.sub("_", raw)
    if not raw or raw in (".", ".."):
        return f"image.{ext}"
    if len(raw) > MAX_LABEL_CHARS:
        stem, dot, suffix = raw.rpartition(".")
        if dot and len(suffix) <= 8:
            raw = stem[: MAX_LABEL_CHARS - len(suffix) - 1] + "." + suffix
        else:
            raw = raw[:MAX_LABEL_CHARS]
    return raw


@dataclass(frozen=True)
class Attachment:
    attachment_id: str
    filename: str
    mime: str
    width: int
    height: int
    size_bytes: int
    sha256: str
    data: bytes

    @property
    def data_url(self) -> str:
        encoded = base64.b64encode(self.data).decode("ascii")
        return f"data:{self.mime};base64,{encoded}"

    @property
    def size_label(self) -> str:
        if self.size_bytes < 1024:
            return f"{self.size_bytes} B"
        if self.size_bytes < 1024 * 1024:
            return f"{self.size_bytes / 1024:.1f} KB"
        return f"{self.size_bytes / (1024 * 1024):.1f} MB"


class AttachmentTray:
    """Ordered set of pending image attachments for the composer."""

    def __init__(self, max_count: int = MAX_ATTACHMENTS,
                 max_file_bytes: int = MAX_FILE_BYTES,
                 max_total_bytes: int = MAX_TRAY_BYTES):
        if max_count < 1:
            raise ValueError("max_count must be >= 1")
        self.max_count = max_count
        self.max_file_bytes = max_file_bytes
        self.max_total_bytes = max_total_bytes
        self._items: List[Attachment] = []
        self._next_id = 1

    @property
    def items(self) -> List[Attachment]:
        return list(self._items)

    def __len__(self) -> int:
        return len(self._items)

    @property
    def total_bytes(self) -> int:
        return sum(a.size_bytes for a in self._items)

    def has_sha(self, sha256: str) -> bool:
        return any(a.sha256 == sha256 for a in self._items)

    def add(self, data: bytes, filename: Optional[str] = None) -> Attachment:
        """Validate and append one pasted/dropped image.

        Raises ``AttachmentError`` with a user-facing reason on rejection.
        """
        info = sniff_image(data)
        size = len(data)
        if size > self.max_file_bytes:
            raise AttachmentError(
                f"image is {size} bytes; limit is {self.max_file_bytes} bytes")
        if len(self._items) >= self.max_count:
            raise AttachmentError(f"attachment limit reached ({self.max_count})")
        if self.total_bytes + size > self.max_total_bytes:
            raise AttachmentError("total attachment size limit exceeded")
        digest = hashlib.sha256(data).hexdigest()
        if self.has_sha(digest):
            raise AttachmentError("duplicate image already attached")
        att = Attachment(
            attachment_id=f"img-{self._next_id}",
            filename=sanitize_filename(filename, info.ext),
            mime=info.mime,
            width=info.width,
            height=info.height,
            size_bytes=size,
            sha256=digest,
            data=bytes(data),
        )
        self._next_id += 1
        self._items.append(att)
        return att

    def add_paste(self, clipboard_items: Iterable[bytes],
                  filename: Optional[str] = None) -> List[Attachment]:
        """Accept images from a paste event; skips items that fail validation."""
        added: List[Attachment] = []
        for idx, raw in enumerate(clipboard_items):
            try:
                added.append(self.add(raw, filename or f"pasted-{idx + 1}.png"))
            except AttachmentError:
                continue
        return added

    def add_drop(self, files: Iterable[tuple[bytes, str]]) -> tuple[List[Attachment], List[str]]:
        """Accept ``(data, filename)`` pairs from a drop event.

        Returns ``(added, errors)`` so the UI can show per-file feedback while
        keeping all valid files.
        """
        added: List[Attachment] = []
        errors: List[str] = []
        for raw, name in files:
            try:
                added.append(self.add(raw, name))
            except AttachmentError as exc:
                errors.append(f"{sanitize_filename(name, 'bin')}: {exc}")
        return added, errors

    def remove(self, attachment_id: str) -> bool:
        before = len(self._items)
        self._items = [a for a in self._items if a.attachment_id != attachment_id]
        return len(self._items) != before

    def clear(self) -> None:
        self._items.clear()

    def message_parts(self) -> List[dict]:
        """OpenAI-style image parts for the pending attachments."""
        return [
            {"type": "image_url",
             "image_url": {"url": a.data_url, "detail": "auto"}}
            for a in self._items
        ]


def render_css() -> str:
    return (
        ".image-tray{display:flex;flex-wrap:wrap;gap:8px;padding:8px;border:1px dashed #3b4252;"
        "border-radius:8px;min-height:64px;align-items:center;}"
        ".image-tray.drag-over{background:#2b3446;border-color:#88c0d0;}"
        ".image-chip{position:relative;display:flex;align-items:center;gap:8px;background:#1b1f27;"
        "color:#e6e9ef;border-radius:8px;padding:6px 10px;font:12px sans-serif;}"
        ".image-chip img{width:40px;height:40px;object-fit:cover;border-radius:4px;}"
        ".image-chip button.remove{background:none;border:none;color:#bf616a;cursor:pointer;"
        "font-size:14px;line-height:1;}"
        ".image-tray .attach-hint{color:#9ca3af;font-size:12px;}"
    )


def render_js() -> str:
    return (
        "(function(){"
        "var tray=document.querySelector('.image-tray');if(!tray)return;"
        "tray.addEventListener('dragover',function(e){e.preventDefault();tray.classList.add('drag-over');});"
        "tray.addEventListener('dragleave',function(){tray.classList.remove('drag-over');});"
        "tray.addEventListener('drop',function(e){e.preventDefault();tray.classList.remove('drag-over');"
        "var ev=new CustomEvent('image-attach-drop',{detail:{files:Array.from(e.dataTransfer.files)}});"
        "tray.dispatchEvent(ev);});"
        "tray.addEventListener('paste',function(e){"
        "var items=Array.from(e.clipboardData&&e.clipboardData.items||[]).filter(function(i){return i.type.indexOf('image/')===0;});"
        "if(!items.length)return;e.preventDefault();"
        "var files=items.map(function(i){return i.getAsFile();}).filter(Boolean);"
        "var ev=new CustomEvent('image-attach-paste',{detail:{files:files}});"
        "tray.dispatchEvent(ev);});"
        "tray.addEventListener('click',function(e){"
        "var btn=e.target.closest('button.remove');if(!btn)return;"
        "var ev=new CustomEvent('image-attach-remove',{detail:{attachmentId:btn.dataset.id}});"
        "tray.dispatchEvent(ev);});"
        "})();"
    )


def render_component(tray: AttachmentTray) -> str:
    """Render the thumbnail tray; empty tray shows the paste/drop hint."""
    if not isinstance(tray, AttachmentTray):
        raise TypeError("render_component expects an AttachmentTray")
    if not tray.items:
        return (
            '<div class="image-tray" data-count="0" tabindex="0">'
            '<span class="attach-hint">Paste (Ctrl+V) or drop images here</span></div>'
        )
    chips = []
    for att in tray.items:
        alt = html.escape(att.filename, quote=True)
        chips.append(
            f'<div class="image-chip" data-id="{html.escape(att.attachment_id, quote=True)}" '
            f'data-mime="{html.escape(att.mime, quote=True)}" '
            f'data-size="{att.size_bytes}" data-width="{att.width}" data-height="{att.height}">'
            f'<img src="{att.data_url}" alt="{alt}" title="{alt}">'
            f'<span class="meta">{html.escape(att.filename)} &middot; '
            f'{att.width}&times;{att.height} &middot; {html.escape(att.size_label)}</span>'
            f'<button type="button" class="remove" data-id="{html.escape(att.attachment_id, quote=True)}" '
            f'aria-label="Remove {alt}">&times;</button></div>'
        )
    return (
        f'<div class="image-tray" data-count="{len(tray.items)}" tabindex="0">'
        + "".join(chips)
        + "</div>"
    )


def _png(width: int, height: int) -> bytes:
    ihdr = (width.to_bytes(4, "big") + height.to_bytes(4, "big")
            + b"\x08\x06\x00\x00\x00")
    return b"\x89PNG\r\n\x1a\n" + (13).to_bytes(4, "big") + b"IHDR" + ihdr + b"\x00\x00\x00\x00"


def main() -> int:
    tray = AttachmentTray()
    att = tray.add(_png(640, 480), "screenshot.png")
    assert (att.mime, att.width, att.height) == ("image/png", 640, 480)
    assert tray.message_parts()[0]["image_url"]["url"].startswith("data:image/png;base64,")
    out = render_component(tray)
    assert 'data-count="1"' in out and "screenshot.png" in out
    removed, errors = tray.add_drop([(_png(10, 10), "a.png"), (b"not an image", "bad.txt")])
    assert len(removed) == 1 and len(errors) == 1
    assert tray.remove(removed[0].attachment_id)
    print(TOKEN)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
