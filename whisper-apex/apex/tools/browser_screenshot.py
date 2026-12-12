"""Browser screenshot capture linked to task step IDs."""

from __future__ import annotations

import hashlib
import os
import struct
import zlib
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class ScreenshotArtifact:
    task_id: str
    step_id: str
    path: str
    sha256: str
    bytes: int
    width: int
    height: int


def _encode_png_rgb(width: int, height: int, rgb_rows: bytes) -> bytes:
    """Encode raw RGB rows (each row prefixed with filter byte 0) into a valid PNG."""
    def chunk(tag: bytes, data: bytes) -> bytes:
        crc = zlib.crc32(tag + data) & 0xFFFFFFFF
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", crc)

    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    idat = zlib.compress(rgb_rows, level=6)
    return (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", ihdr)
        + chunk(b"IDAT", idat)
        + chunk(b"IEND", b"")
    )


def capture_screenshot(
    task_id: str,
    step_id: str,
    artifact_dir: str,
    page: Any = None,
    width: int = 128,
    height: int = 72,
) -> ScreenshotArtifact:
    """Capture a PNG screenshot linked to `task_id` and `step_id` and store it cleanly."""
    out_dir = os.path.join(artifact_dir, task_id)
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, f"{step_id}.png")

    if page is not None and hasattr(page, "screenshot"):
        page.screenshot(path=out_path)
    else:
        row_stride = 1 + width * 3
        buf = bytearray(row_stride * height)
        seed = zlib.crc32(f"{task_id}:{step_id}".encode("utf-8")) & 0xFF
        for y in range(height):
            off = y * row_stride
            buf[off] = 0  # filter type 0
            for x in range(width):
                px = off + 1 + x * 3
                buf[px] = (x + seed) & 0xFF
                buf[px + 1] = (y * 2 + seed) & 0xFF
                buf[px + 2] = 0x40
        png_bytes = _encode_png_rgb(width, height, bytes(buf))
        with open(out_path, "wb") as f:
            f.write(png_bytes)

    with open(out_path, "rb") as f:
        data = f.read()
    return ScreenshotArtifact(
        task_id=task_id,
        step_id=step_id,
        path=out_path,
        sha256=hashlib.sha256(data).hexdigest(),
        bytes=len(data),
        width=width,
        height=height,
    )
