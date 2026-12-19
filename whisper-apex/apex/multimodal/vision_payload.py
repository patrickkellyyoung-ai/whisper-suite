"""Prepare bounded image attachments for OpenAI-compatible chat endpoints."""
from __future__ import annotations

import base64
import io
from pathlib import Path
from typing import Literal, TypedDict

from PIL import Image, ImageOps, UnidentifiedImageError

MAX_INPUT_BYTES = 20 * 1024 * 1024
MAX_PIXELS = 24_000_000
FORMATS = ("PNG", "JPEG", "WEBP")
Detail = Literal["auto", "low", "high"]


class ImageURL(TypedDict):
    url: str
    detail: Detail


class ImagePart(TypedDict):
    type: Literal["image_url"]
    image_url: ImageURL


def image_part(
    source: Path | bytes,
    *,
    max_edge: int = 1024,
    detail: Detail = "auto",
) -> ImagePart:
    """Return one chat image part, stripping metadata and preserving transparency."""
    if type(max_edge) is not int or not 1 <= max_edge <= 2048:
        raise ValueError("max_edge must be an integer from 1 to 2048")
    if detail not in ("auto", "low", "high"):
        raise ValueError(f"Unknown image detail: {detail!r}")
    if isinstance(source, Path):
        with source.open("rb") as stream:
            data = stream.read(MAX_INPUT_BYTES + 1)
    else:
        data = source
    if not data or len(data) > MAX_INPUT_BYTES:
        raise ValueError("Image must be nonempty and no larger than 20 MiB")

    output = io.BytesIO()
    try:
        with Image.open(io.BytesIO(data), formats=FORMATS) as image:
            if image.width * image.height > MAX_PIXELS:
                raise ValueError("Image exceeds the decoded pixel limit")
            if getattr(image, "is_animated", False):
                raise ValueError("Animated attachments are not supported")
            oriented = ImageOps.exif_transpose(image)
            alpha = "A" in oriented.getbands() or "transparency" in oriented.info
            pixels = oriented.convert("RGBA" if alpha else "RGB")
            pixels.thumbnail((max_edge, max_edge), Image.Resampling.LANCZOS)
            pixels.info.clear()
            if alpha:
                pixels.save(output, format="PNG")
                mime = "image/png"
            else:
                pixels.save(output, format="JPEG", quality=88, optimize=True)
                mime = "image/jpeg"
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError) as exc:
        raise ValueError(f"Cannot decode a supported image: {exc}") from exc

    encoded = base64.b64encode(output.getvalue()).decode("ascii")
    return {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{encoded}", "detail": detail}}


def main() -> int:
    import pytest

    tests = Path(__file__).with_name("test_apex2_098_vision_payload.py")
    result = pytest.main([str(tests), "-q", "-p", "no:cacheprovider"])
    if result == pytest.ExitCode.OK:
        print("APEX2-098-R2 VISION PAYLOAD PASSED")
    return int(result)


if __name__ == "__main__":
    raise SystemExit(main())
