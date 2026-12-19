"""Exercise the actual Pillow decoder and decode generated chat payloads."""
import base64
import io

import pytest
from PIL import Image

from vision_payload import image_part


def unpack(part):
    assert part["type"] == "image_url"
    prefix, data = part["image_url"]["url"].split(",", 1)
    return prefix, Image.open(io.BytesIO(base64.b64decode(data, validate=True)))


def test_alpha_image_remains_transparent_and_is_not_upscaled(tmp_path):
    path = tmp_path / "attachment.png"
    original = Image.new("RGBA", (16, 8), (0, 0, 0, 0))
    original.putpixel((8, 4), (240, 20, 92, 170))
    original.save(path)
    part = image_part(path, detail="high")
    prefix, image = unpack(part)
    with image:
        assert prefix == "data:image/png;base64"
        assert image.size == original.size and image.mode == "RGBA"
        assert image.tobytes() == original.tobytes()
        assert part["image_url"]["detail"] == "high"


def test_exif_orientation_precedes_resize_and_metadata_is_removed():
    source = io.BytesIO()
    original = Image.new("RGB", (240, 120), "red")
    original.paste("blue", (120, 0, 240, 120))
    exif = Image.Exif()
    exif[274] = 6
    exif[270] = "private note"
    original.save(source, format="JPEG", exif=exif)
    prefix, image = unpack(image_part(source.getvalue(), max_edge=80))
    with image:
        assert prefix == "data:image/jpeg;base64"
        assert image.size == (40, 80)
        assert image.getpixel((20, 10))[0] > 230
        assert image.getpixel((20, 70))[2] > 230
        assert not image.getexif()


def test_unreadable_or_animated_input_is_rejected():
    with pytest.raises(ValueError, match="Cannot decode"):
        image_part(b"not an image")
    first = Image.new("RGB", (8, 8), "red")
    second = Image.new("RGB", (8, 8), "blue")
    source = io.BytesIO()
    first.save(source, format="PNG", save_all=True, append_images=[second], duration=100)
    with pytest.raises(ValueError, match="Animated"):
        image_part(source.getvalue())


def test_attachment_limits_are_applied_before_processing(monkeypatch):
    import vision_payload

    monkeypatch.setattr(vision_payload, "MAX_INPUT_BYTES", 8)
    with pytest.raises(ValueError, match="nonempty"):
        image_part(b"oversized")
    with pytest.raises(ValueError, match="max_edge"):
        image_part(b"unused", max_edge=True)
