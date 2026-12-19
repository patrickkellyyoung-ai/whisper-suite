"""WHISP-407 acceptance: resize/crop/rotate/flip/save on generated images."""
import sys
from pathlib import Path

import pytest

PIL_Image = pytest.importorskip("PIL.Image")
np = pytest.importorskip("numpy")

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from whisper_lang.runtime.image_bridge import (  # noqa: E402
    ImageBridgeError, array_to_image, center_crop, convert_mode, crop_box,
    flip, image_info, image_to_array, load_image, quick_resize, resize_exact,
    resize_to_fit, rotate, save_image,
)


@pytest.fixture()
def gradient(tmp_path):
    img = PIL_Image.new("RGB", (40, 20))
    px = img.load()
    for x in range(40):
        for y in range(20):
            px[x, y] = (x * 6 % 256, y * 12 % 256, 128)
    path = tmp_path / "src.png"
    img.save(path)
    return path


def test_load_and_info(gradient):
    info = image_info(gradient)
    assert info["width"] == 40 and info["height"] == 20
    assert info["mode"] == "RGB" and info["format"] == "PNG"
    img = load_image(gradient)
    assert img.getpixel((0, 0)) == (0, 0, 128)
    with pytest.raises(ImageBridgeError, match="ENOENT"):
        load_image(gradient.parent / "missing.png")
    with pytest.raises(ImageBridgeError, match="BAD_IMAGE"):
        load_image(b"not an image")


def test_resize_fit_preserves_aspect_and_never_upscales(gradient):
    img = load_image(gradient)
    small = resize_to_fit(img, (10, 10))
    assert small.size == (10, 5)
    big = resize_to_fit(img, (400, 400))
    assert big.size == (40, 20)  # no upscale
    exact = resize_exact(img, (8, 8))
    assert exact.size == (8, 8)
    with pytest.raises(ImageBridgeError):
        resize_exact(img, (0, 5))
    with pytest.raises(ImageBridgeError):
        resize_to_fit(img, (10, 10), resample="warp")


def test_crop_center_and_box_validation(gradient):
    img = load_image(gradient)
    cropped = crop_box(img, (5, 5, 15, 12))
    assert cropped.size == (10, 7)
    assert cropped.getpixel((0, 0)) == img.getpixel((5, 5))
    centered = center_crop(img, (20, 10))
    assert centered.size == (20, 10)
    assert centered.getpixel((0, 0)) == img.getpixel((10, 5))
    with pytest.raises(ImageBridgeError, match="BAD_BOX"):
        crop_box(img, (0, 0, 41, 5))  # outside
    with pytest.raises(ImageBridgeError, match="BAD_BOX"):
        crop_box(img, (5, 5, 5, 9))  # empty
    with pytest.raises(ImageBridgeError):
        center_crop(img, (100, 10))


def test_rotate_flip_convert_pixels(gradient):
    img = load_image(gradient)
    rotated = rotate(img, 90, expand=True)
    assert rotated.size == (20, 40)
    flipped = flip(img, horizontal=True)
    assert flipped.getpixel((0, 0)) == img.getpixel((39, 0))
    flipped_v = flip(img, vertical=True)
    assert flipped_v.getpixel((0, 0)) == img.getpixel((0, 19))
    gray = convert_mode(img, "L")
    assert gray.mode == "L"
    with pytest.raises(ImageBridgeError):
        convert_mode(img, "")


def test_save_round_trip_and_jpeg_flatten(tmp_path):
    rgba = PIL_Image.new("RGBA", (6, 4), (10, 20, 30, 128))
    png_path = tmp_path / "out.png"
    save_image(rgba, png_path)
    loaded = load_image(png_path)
    assert loaded.size == (6, 4) and loaded.getpixel((0, 0)) == (10, 20, 30, 128)

    jpg_path = tmp_path / "out.jpg"
    save_image(rgba, jpg_path)  # RGBA flattened for JPEG automatically
    info = image_info(jpg_path)
    assert info["format"] == "JPEG" and info["mode"] == "RGB"

    with pytest.raises(ImageBridgeError, match="BAD_FORMAT"):
        save_image(rgba, tmp_path / "out.xyz")


def test_quick_resize_file_to_file(gradient, tmp_path):
    dest = tmp_path / "thumb.png"
    quick_resize(gradient, dest, (8, 8))
    assert image_info(dest)["width"] == 8


def test_numpy_interop(gradient):
    img = load_image(gradient)
    arr = image_to_array(img)
    assert arr.shape == (20, 40, 3) and arr.dtype == np.uint8
    assert tuple(arr[0, 0]) == (0, 0, 128)
    back = array_to_image(arr)
    assert back.size == (40, 20) and back.mode == "RGB"
    assert back.getpixel((3, 2)) == img.getpixel((3, 2))
    gray = array_to_image(np.zeros((5, 5), dtype=np.uint8))
    assert gray.mode == "L"
    with pytest.raises(ImageBridgeError, match="BAD_DTYPE"):
        array_to_image(np.zeros((2, 2), dtype=np.float64))
    with pytest.raises(ImageBridgeError, match="BAD_SHAPE"):
        array_to_image(np.zeros((2, 2, 2), dtype=np.uint8))


if __name__ == "__main__":
    rc = pytest.main([__file__, "-v"])
    if rc == 0:
        print("PASS: resize/crop/rotate/flip pixel-exact; save/load round-trips; NumPy interop")
        print("WHISP-407 PASS: Pillow/image helper bridge for quick image resize/crop scripts")
    raise SystemExit(rc)
