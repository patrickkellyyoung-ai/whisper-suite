"""WHISP-357: Multimodal image input helper (`ai.vision(image_path, prompt)`)."""

from __future__ import annotations

import base64
import mimetypes
from pathlib import Path
from typing import Any, Callable, Dict


def build_vision_payload(image_path: str | Path, prompt: str) -> Dict[str, Any]:
    path = Path(image_path)
    if not path.exists():
        raise FileNotFoundError(f"Image not found: {path}")
    raw = path.read_bytes()
    mime, _ = mimetypes.guess_type(str(path))
    return {
        "prompt": prompt,
        "mime_type": mime or "application/octet-stream",
        "image_base64": base64.b64encode(raw).decode("ascii"),
        "bytes": len(raw),
    }


def vision(
    image_path: str | Path,
    prompt: str,
    handler: Callable[[Dict[str, Any]], str] | None = None,
) -> str:
    payload = build_vision_payload(image_path, prompt)
    if handler is not None:
        return handler(payload)
    return f"[{payload['mime_type']} {payload['bytes']}B] {prompt}"
