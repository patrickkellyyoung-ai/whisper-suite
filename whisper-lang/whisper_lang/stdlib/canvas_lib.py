"""WHISP-530: Browser Canvas 2D drawing stdlib (`std.canvas`) for `--js`.

Provides a Whisper stdlib module for HTML5 Canvas 2D drawing API.
Works in both VM (with JS interop) and native JS compilation targets.
"""

from __future__ import annotations


class CanvasError(Exception):
    """Raised when canvas operations fail."""


class CanvasRenderingContext2D:
    """2D rendering context for Canvas."""

    def __init__(self, canvas: "HTMLCanvasElement") -> None:
        self._canvas = canvas

    # Drawing rectangles
    def fill_rect(self, x: float, y: float, width: float, height: float) -> None:
        self._js_fill_rect(x, y, width, height)

    def stroke_rect(self, x: float, y: float, width: float, height: float) -> None:
        self._js_stroke_rect(x, y, width, height)

    def clear_rect(self, x: float, y: float, width: float, height: float) -> None:
        self._js_clear_rect(x, y, width, height)

    # Path methods
    def begin_path(self) -> None:
        self._js_begin_path()

    def close_path(self) -> None:
        self._js_close_path()

    def move_to(self, x: float, y: float) -> None:
        self._js_move_to(x, y)

    def line_to(self, x: float, y: float) -> None:
        self._js_line_to(x, y)

    def arc(
        self,
        x: float,
        y: float,
        radius: float,
        start_angle: float,
        end_angle: float,
        counterclockwise: bool = False,
    ) -> None:
        self._js_arc(x, y, radius, start_angle, end_angle, counterclockwise)

    def rect(self, x: float, y: float, width: float, height: float) -> None:
        self._js_rect(x, y, width, height)

    # Drawing paths
    def fill(self) -> None:
        self._js_fill()

    def stroke(self) -> None:
        self._js_stroke()

    # Text
    def fill_text(self, text: str, x: float, y: float, max_width: Optional[float] = None) -> None:
        self._js_fill_text(text, x, y, max_width)

    def stroke_text(self, text: str, x: float, y: float, max_width: Optional[float] = None) -> None:
        self._js_stroke_text(text, x, y, max_width)

    def measure_text(self, text: str) -> "TextMetrics":
        return self._js_measure_text(text)

    # Images
    def draw_image(
        self,
        image: Any,
        dx: float,
        dy: float,
        dw: Optional[float] = None,
        dh: Optional[float] = None,
        sx: Optional[float] = None,
        sy: Optional[float] = None,
        sw: Optional[float] = None,
        sh: Optional[float] = None,
    ) -> None:
        self._js_draw_image(image, dx, dy, dw, dh, sx, sy, sw, sh)

    # Transformations
    def save(self) -> None:
        self._js_save()

    def restore(self) -> None:
        self._js_restore()

    def scale(self, x: float, y: float) -> None:
        self._js_scale(x, y)

    def rotate(self, angle: float) -> None:
        self._js_rotate(angle)

    def translate(self, x: float, y: float) -> None:
        self._js_translate(x, y)

    def transform(
        self,
        a: float,
        b: float,
        c: float,
        d: float,
        e: float,
        f: float,
    ) -> None:
        self._js_transform(a, b, c, d, e, f)

    def set_transform(
        self,
        a: float,
        b: float,
        c: float,
        d: float,
        e: float,
        f: float,
    ) -> None:
        self._js_set_transform(a, b, c, d, e, f)

    # Styles
    @property
    def fill_style(self) -> str:
        return self._js_get_fill_style()

    @fill_style.setter
    def fill_style(self, value: str) -> None:
        self._js_set_fill_style(value)

    @property
    def stroke_style(self) -> str:
        return self._js_get_stroke_style()

    @stroke_style.setter
    def stroke_style(self, value: str) -> None:
        self._js_set_stroke_style(value)

    @property
    def line_width(self) -> float:
        return self._js_get_line_width()

    @line_width.setter
    def line_width(self, value: float) -> None:
        self._js_set_line_width(value)

    @property
    def line_cap(self) -> str:
        return self._js_get_line_cap()

    @line_cap.setter
    def line_cap(self, value: str) -> None:
        self._js_set_line_cap(value)

    @property
    def line_join(self) -> str:
        return self._js_get_line_join()

    @line_join.setter
    def line_join(self, value: str) -> None:
        self._js_set_line_join(value)

    @property
    def font(self) -> str:
        return self._js_get_font()

    @font.setter
    def font(self, value: str) -> None:
        self._js_set_font(value)

    @property
    def text_align(self) -> str:
        return self._js_get_text_align()

    @text_align.setter
    def text_align(self, value: str) -> None:
        self._js_set_text_align(value)

    @property
    def text_baseline(self) -> str:
        return self._js_get_text_baseline()

    @text_baseline.setter
    def text_baseline(self, value: str) -> None:
        self._js_set_text_baseline(value)

    # JS interop methods (implemented differently per target)
    def _js_fill_rect(self, x: float, y: float, w: float, h: float) -> None:
        raise NotImplementedError("JS interop not available in this context")

    def _js_stroke_rect(self, x: float, y: float, w: float, h: float) -> None:
        raise NotImplementedError("JS interop not available in this context")

    def _js_clear_rect(self, x: float, y: float, w: float, h: float) -> None:
        raise NotImplementedError("JS interop not available in this context")

    def _js_begin_path(self) -> None:
        raise NotImplementedError("JS interop not available in this context")

    def _js_close_path(self) -> None:
        raise NotImplementedError("JS interop not available in this context")

    def _js_move_to(self, x: float, y: float) -> None:
        raise NotImplementedError("JS interop not available in this context")

    def _js_line_to(self, x: float, y: float) -> None:
        raise NotImplementedError("JS interop not available in this context")

    def _js_arc(
        self,
        x: float,
        y: float,
        r: float,
        start: float,
        end: float,
        ccw: bool,
    ) -> None:
        raise NotImplementedError("JS interop not available in this context")

    def _js_rect(self, x: float, y: float, w: float, h: float) -> None:
        raise NotImplementedError("JS interop not available in this context")

    def _js_fill(self) -> None:
        raise NotImplementedError("JS interop not available in this context")

    def _js_stroke(self) -> None:
        raise NotImplementedError("JS interop not available in this context")

    def _js_fill_text(self, text: str, x: float, y: float, max_w: Optional[float]) -> None:
        raise NotImplementedError("JS interop not available in this context")

    def _js_stroke_text(self, text: str, x: float, y: float, max_w: Optional[float]) -> None:
        raise NotImplementedError("JS interop not available in this context")

    def _js_measure_text(self, text: str) -> "TextMetrics":
        raise NotImplementedError("JS interop not available in this context")

    def _js_draw_image(
        self,
        img: Any,
        dx: float,
        dy: float,
        dw: Optional[float],
        dh: Optional[float],
        sx: Optional[float],
        sy: Optional[float],
        sw: Optional[float],
        sh: Optional[float],
    ) -> None:
        raise NotImplementedError("JS interop not available in this context")

    def _js_save(self) -> None:
        raise NotImplementedError("JS interop not available in this context")

    def _js_restore(self) -> None:
        raise NotImplementedError("JS interop not available in this context")

    def _js_scale(self, x: float, y: float) -> None:
        raise NotImplementedError("JS interop not available in this context")

    def _js_rotate(self, angle: float) -> None:
        raise NotImplementedError("JS interop not available in this context")

    def _js_translate(self, x: float, y: float) -> None:
        raise NotImplementedError("JS interop not available in this context")

    def _js_transform(self, a: float, b: float, c: float, d: float, e: float, f: float) -> None:
        raise NotImplementedError("JS interop not available in this context")

    def _js_set_transform(self, a: float, b: float, c: float, d: float, e: float, f: float) -> None:
        raise NotImplementedError("JS interop not available in this context")

    def _js_get_fill_style(self) -> str:
        raise NotImplementedError("JS interop not available in this context")

    def _js_set_fill_style(self, value: str) -> None:
        raise NotImplementedError("JS interop not available in this context")

    def _js_get_stroke_style(self) -> str:
        raise NotImplementedError("JS interop not available in this context")

    def _js_set_stroke_style(self, value: str) -> None:
        raise NotImplementedError("JS interop not available in this context")

    def _js_get_line_width(self) -> float:
        raise NotImplementedError("JS interop not available in this context")

    def _js_set_line_width(self, value: float) -> None:
        raise NotImplementedError("JS interop not available in this context")

    def _js_get_line_cap(self) -> str:
        raise NotImplementedError("JS interop not available in this context")

    def _js_set_line_cap(self, value: str) -> None:
        raise NotImplementedError("JS interop not available in this context")

    def _js_get_line_join(self) -> str:
        raise NotImplementedError("JS interop not available in this context")

    def _js_set_line_join(self, value: str) -> None:
        raise NotImplementedError("JS interop not available in this context")

    def _js_get_font(self) -> str:
        raise NotImplementedError("JS interop not available in this context")

    def _js_set_font(self, value: str) -> None:
        raise NotImplementedError("JS interop not available in this context")

    def _js_get_text_align(self) -> str:
        raise NotImplementedError("JS interop not available in this context")

    def _js_set_text_align(self, value: str) -> None:
        raise NotImplementedError("JS interop not available in this context")

    def _js_get_text_baseline(self) -> str:
        raise NotImplementedError("JS interop not available in this context")

    def _js_set_text_baseline(self, value: str) -> None:
        raise NotImplementedError("JS interop not available in this context")


class TextMetrics:
    """Text measurement results."""

    def __init__(self, width: float) -> None:
        self.width = width


class HTMLCanvasElement:
    """HTML Canvas element wrapper."""

    def __init__(self, width: int = 300, height: int = 150) -> None:
        self.width = width
        self.height = height

    def get_context(self, context_id: str) -> Optional[CanvasRenderingContext2D]:
        if context_id == "2d":
            return CanvasRenderingContext2D(self)
        return None

    def to_data_url(self, type_: str = "image/png", quality: Optional[float] = None) -> str:
        return self._js_to_data_url(type_, quality)

    def _js_to_data_url(self, type_: str, quality: Optional[float]) -> str:
        raise NotImplementedError("JS interop not available in this context")


def create_canvas(width: int = 300, height: int = 150) -> HTMLCanvasElement:
    """Create a new canvas element."""
    return HTMLCanvasElement(width, height)


__all__ = [
    "CanvasRenderingContext2D",
    "TextMetrics",
    "HTMLCanvasElement",
    "create_canvas",
]
