"""WHISP-407: Pillow/image helper bridge for quick image scripts.

One-call helpers over Pillow for the image jobs Whisper scripts do
every day: load/save, aspect-preserving ``resize_to_fit``, exact
resizes, box/center crops, rotation, flips, mode conversion, and
NumPy interop (``image_to_array``/``array_to_image`` for HWC uint8).
Misuse (missing files, out-of-range boxes, bad sizes/formats) raises
typed ``ImageBridgeError`` instead of Pillow tracebacks. Pillow and
NumPy are imported lazily; loading always returns a fully-decoded
image the caller may use after closing the source handle.
"""
from __future__ import annotations

from pathlib import Path


class ImageBridgeError(ValueError):
    def __init__(self, code: str, message: str):
        super().__init__(f"{code}: {message}")
        self.code = code


def _pil():
    try:
        import PIL.Image
        return PIL.Image
    except ImportError as exc:  # pragma: no cover - host dependent
        raise ImageBridgeError(
            "PIL_MISSING", f"Pillow is not available on this host: {exc}") from exc


def _size_pair(value, what: str) -> tuple[int, int]:
    try:
        w, h = value
        w, h = int(w), int(h)
    except (TypeError, ValueError) as exc:
        raise ImageBridgeError(
            "BAD_SIZE", f"{what} must be a (width, height) pair, got {value!r}") from exc
    if w <= 0 or h <= 0:
        raise ImageBridgeError("BAD_SIZE", f"{what} dimensions must be positive, got {(w, h)}")
    return w, h


def _resample_filter(Image, name: str):
    filters = {"nearest": Image.NEAREST, "bilinear": Image.BILINEAR,
               "bicubic": Image.BICUBIC, "lanczos": Image.LANCZOS,
               "box": Image.BOX, "hamming": Image.HAMMING}
    key = str(name).lower()
    if key not in filters:
        raise ImageBridgeError(
            "BAD_FILTER", f"unknown resample filter {name!r}; choices: {sorted(filters)}")
    return filters[key]


def load_image(source):
    """Load from a path or bytes; returns a decoded, independent image."""
    Image = _pil()
    import io
    if isinstance(source, (bytes, bytearray)):
        try:
            with Image.open(io.BytesIO(bytes(source))) as img:
                img.load()
                return img.copy()
        except Exception as exc:
            raise ImageBridgeError("BAD_IMAGE", f"cannot decode image bytes: {exc}") from exc
    path = Path(source)
    if not path.is_file():
        raise ImageBridgeError("ENOENT", f"image file not found: {source}")
    try:
        with Image.open(path) as img:
            img.load()
            return img.copy()
    except Exception as exc:
        raise ImageBridgeError("BAD_IMAGE", f"cannot open {path}: {exc}") from exc


def image_info(source) -> dict:
    Image = _pil()
    import io
    if isinstance(source, (bytes, bytearray)):
        handle = io.BytesIO(bytes(source))
    else:
        path = Path(source)
        if not path.is_file():
            raise ImageBridgeError("ENOENT", f"image file not found: {source}")
        handle = path
    try:
        with Image.open(handle) as img:
            return {"format": img.format, "width": img.width,
                    "height": img.height, "mode": img.mode,
                    "size": (img.width, img.height)}
    except ImageBridgeError:
        raise
    except Exception as exc:
        raise ImageBridgeError("BAD_IMAGE", f"cannot open {source}: {exc}") from exc


def resize_to_fit(img, max_size, *, resample: str = "lanczos"):
    """Aspect-preserving downscale (never upscale) to fit ``max_size``."""
    Image = _pil()
    mw, mh = _size_pair(max_size, "max_size")
    img = img.copy()
    img.thumbnail((mw, mh), _resample_filter(Image, resample))
    return img


def resize_exact(img, size, *, resample: str = "lanczos"):
    Image = _pil()
    return img.resize(_size_pair(size, "size"), _resample_filter(Image, resample))


def crop_box(img, box):
    """Crop to (left, upper, right, lower); box must lie inside the image."""
    try:
        left, upper, right, lower = (int(v) for v in box)
    except (TypeError, ValueError) as exc:
        raise ImageBridgeError(
            "BAD_BOX", f"box must be (left, upper, right, lower), got {box!r}") from exc
    if left < 0 or upper < 0 or right > img.width or lower > img.height \
            or right <= left or lower <= upper:
        raise ImageBridgeError(
            "BAD_BOX",
            f"box {(left, upper, right, lower)} must be non-empty and inside "
            f"{img.width}x{img.height}")
    return img.crop((left, upper, right, lower))


def center_crop(img, size):
    w, h = _size_pair(size, "size")
    if w > img.width or h > img.height:
        raise ImageBridgeError(
            "BAD_BOX", f"cannot center-crop {w}x{h} from {img.width}x{img.height}")
    left = (img.width - w) // 2
    upper = (img.height - h) // 2
    return img.crop((left, upper, left + w, upper + h))


def rotate(img, degrees: float, *, expand: bool = False, resample: str = "nearest"):
    Image = _pil()
    return img.rotate(float(degrees), expand=expand,
                      resample=_resample_filter(Image, resample))


def flip(img, *, horizontal: bool = False, vertical: bool = False):
    Image = _pil()
    out = img
    if horizontal:
        out = out.transpose(Image.FLIP_LEFT_RIGHT)
    if vertical:
        out = out.transpose(Image.FLIP_TOP_BOTTOM)
    return out


def convert_mode(img, mode: str):
    if not isinstance(mode, str) or not mode:
        raise ImageBridgeError("BAD_MODE", f"mode must be a non-empty string, got {mode!r}")
    return img.convert(mode)


def save_image(img, path, *, format: str | None = None) -> Path:
    """Save to ``path``; format inferred from extension when omitted.
    RGBA/palette images are flattened onto RGB for JPEG."""
    Image = _pil()
    path = Path(path)
    fmt = (format or path.suffix.lstrip(".")).upper()
    if fmt in ("JPG", "JPEG"):
        fmt = "JPEG"
        if img.mode not in ("RGB", "L"):
            img = img.convert("RGB")
    if fmt not in ("PNG", "JPEG", "BMP", "GIF", "WEBP"):
        raise ImageBridgeError(
            "BAD_FORMAT", f"unsupported save format {fmt!r}; use PNG/JPEG/BMP/GIF/WEBP")
    path.parent.mkdir(parents=True, exist_ok=True)
    img.save(path, format=fmt)
    return path


def quick_resize(source, dest, max_size, *, resample: str = "lanczos") -> Path:
    """One-call script helper: load -> fit-resize -> save."""
    img = load_image(source)
    try:
        return save_image(resize_to_fit(img, max_size, resample=resample), dest)
    finally:
        img.close()


def image_to_array(img):
    """PIL image -> HWC uint8 NumPy array (lazy NumPy import)."""
    try:
        import numpy as np
    except ImportError as exc:  # pragma: no cover - host dependent
        raise ImageBridgeError(
            "NUMPY_MISSING", f"NumPy is not available on this host: {exc}") from exc
    return np.asarray(img)


def array_to_image(arr, *, mode: str | None = None):
    """HWC uint8 NumPy array -> PIL image (mode inferred from shape)."""
    Image = _pil()
    try:
        import numpy as np
    except ImportError as exc:  # pragma: no cover - host dependent
        raise ImageBridgeError(
            "NUMPY_MISSING", f"NumPy is not available on this host: {exc}") from exc
    arr = np.asarray(arr)
    if arr.dtype != np.uint8:
        raise ImageBridgeError(
            "BAD_DTYPE", f"expected uint8 array, got {arr.dtype}")
    if arr.ndim == 2:
        inferred = "L"
    elif arr.ndim == 3 and arr.shape[2] == 3:
        inferred = "RGB"
    elif arr.ndim == 3 and arr.shape[2] == 4:
        inferred = "RGBA"
    else:
        raise ImageBridgeError(
            "BAD_SHAPE", f"expected an HxW or HxWx3/4 uint8 array, got shape {arr.shape}")
    return Image.fromarray(arr, mode=mode or inferred)


__all__ = [
    "ImageBridgeError", "load_image", "image_info", "resize_to_fit",
    "resize_exact", "crop_box", "center_crop", "rotate", "flip",
    "convert_mode", "save_image", "quick_resize", "image_to_array",
    "array_to_image",
]
