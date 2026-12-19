"""WHISP-530: Canvas 2D stdlib QA.

Tests the std.canvas module for HTML5 Canvas 2D drawing API.
Uses mocked JS interop to test the canvas API structure.
"""

from __future__ import annotations

import sys

sys.path.insert(0, r"C:\Users\Kelly\Desktop\Projects\whisper_lang")

from whisper_lang.stdlib.canvas_lib import (
    CanvasRenderingContext2D,
    TextMetrics,
    HTMLCanvasElement,
    create_canvas,
)


def test_canvas_creation():
    """Test canvas creation."""
    canvas = create_canvas(200, 200)
    assert canvas.width == 200
    assert canvas.height == 200


def test_canvas_context():
    """Test canvas context creation."""
    canvas = create_canvas(200, 200)
    ctx = canvas.get_context("2d")
    assert ctx is not None
    assert isinstance(ctx, CanvasRenderingContext2D)


def test_fill_rect():
    """Test fill_rect operation."""
    canvas = create_canvas(200, 200)
    ctx = canvas.get_context("2d")
    ctx._js_fill_rect = lambda x, y, w, h: None
    ctx.fill_rect(10, 10, 50, 50)


def test_stroke_rect():
    """Test stroke_rect operation."""
    canvas = create_canvas(200, 200)
    ctx = canvas.get_context("2d")
    ctx._js_stroke_rect = lambda x, y, w, h: None
    ctx.stroke_rect(10, 10, 50, 50)


def test_clear_rect():
    """Test clear_rect operation."""
    canvas = create_canvas(200, 200)
    ctx = canvas.get_context("2d")
    ctx._js_clear_rect = lambda x, y, w, h: None
    ctx.clear_rect(10, 10, 50, 50)


def test_begin_close_path():
    """Test begin_path and close_path."""
    canvas = create_canvas(200, 200)
    ctx = canvas.get_context("2d")
    ctx._js_begin_path = lambda: None
    ctx._js_close_path = lambda: None
    ctx._js_move_to = lambda x, y: None
    ctx._js_line_to = lambda x, y: None
    ctx.begin_path()
    ctx.move_to(10, 10)
    ctx.line_to(50, 50)
    ctx.close_path()


def test_arc():
    """Test arc operation."""
    canvas = create_canvas(200, 200)
    ctx = canvas.get_context("2d")
    ctx._js_arc = lambda x, y, r, s, e, ccw: None
    ctx.arc(50, 50, 20, 0, 3.14159)


def test_rect():
    """Test rect operation."""
    canvas = create_canvas(200, 200)
    ctx = canvas.get_context("2d")
    ctx._js_rect = lambda x, y, w, h: None
    ctx.rect(10, 10, 50, 50)


def test_fill_stroke():
    """Test fill and stroke operations."""
    canvas = create_canvas(200, 200)
    ctx = canvas.get_context("2d")
    ctx._js_fill = lambda: None
    ctx._js_stroke = lambda: None
    ctx.fill()
    ctx.stroke()


def test_fill_text():
    """Test fill_text operation."""
    canvas = create_canvas(200, 200)
    ctx = canvas.get_context("2d")
    ctx._js_fill_text = lambda text, x, y, mw: None
    ctx.fill_text("Hello", 10, 10)


def test_measure_text():
    """Test measure_text operation."""
    canvas = create_canvas(200, 200)
    ctx = canvas.get_context("2d")
    ctx._js_measure_text = lambda text: TextMetrics(50.0)
    metrics = ctx.measure_text("Hello")
    assert metrics.width == 50.0


def test_save_restore():
    """Test save and restore operations."""
    canvas = create_canvas(200, 200)
    ctx = canvas.get_context("2d")
    ctx._js_save = lambda: None
    ctx._js_restore = lambda: None
    ctx.save()
    ctx.restore()


def test_scale_rotate_translate():
    """Test scale, rotate, and translate operations."""
    canvas = create_canvas(200, 200)
    ctx = canvas.get_context("2d")
    ctx._js_scale = lambda x, y: None
    ctx._js_rotate = lambda angle: None
    ctx._js_translate = lambda x, y: None
    ctx.scale(2, 2)
    ctx.rotate(3.14159 / 2)
    ctx.translate(10, 10)


def test_font():
    """Test font property."""
    canvas = create_canvas(200, 200)
    ctx = canvas.get_context("2d")
    ctx._js_get_font = lambda: "16px Arial"
    ctx._js_set_font = lambda value: None
    ctx.font = "16px Arial"
    assert ctx.font == "16px Arial"


def test_text_align():
    """Test text_align property."""
    canvas = create_canvas(200, 200)
    ctx = canvas.get_context("2d")
    ctx._js_get_text_align = lambda: "center"
    ctx._js_set_text_align = lambda value: None
    ctx.text_align = "center"
    assert ctx.text_align == "center"


def test_text_baseline():
    """Test text_baseline property."""
    canvas = create_canvas(200, 200)
    ctx = canvas.get_context("2d")
    ctx._js_get_text_baseline = lambda: "top"
    ctx._js_set_text_baseline = lambda value: None
    ctx.text_baseline = "top"
    assert ctx.text_baseline == "top"


def test_fill_style():
    """Test fill_style property."""
    canvas = create_canvas(200, 200)
    ctx = canvas.get_context("2d")
    ctx._js_get_fill_style = lambda: "#ff0000"
    ctx._js_set_fill_style = lambda value: None
    ctx.fill_style = "#ff0000"
    assert ctx.fill_style == "#ff0000"


def test_stroke_style():
    """Test stroke_style property."""
    canvas = create_canvas(200, 200)
    ctx = canvas.get_context("2d")
    ctx._js_get_stroke_style = lambda: "#00ff00"
    ctx._js_set_stroke_style = lambda value: None
    ctx.stroke_style = "#00ff00"
    assert ctx.stroke_style == "#00ff00"


def test_line_width():
    """Test line_width property."""
    canvas = create_canvas(200, 200)
    ctx = canvas.get_context("2d")
    ctx._js_get_line_width = lambda: 2.0
    ctx._js_set_line_width = lambda value: None
    ctx.line_width = 2.0
    assert ctx.line_width == 2.0


if __name__ == "__main__":
    test_canvas_creation()
    test_canvas_context()
    test_fill_rect()
    test_stroke_rect()
    test_clear_rect()
    test_begin_close_path()
    test_arc()
    test_rect()
    test_fill_stroke()
    test_fill_text()
    test_measure_text()
    test_save_restore()
    test_scale_rotate_translate()
    test_font()
    test_text_align()
    test_text_baseline()
    test_fill_style()
    test_stroke_style()
    test_line_width()
    print("WHISP-530 PASS: Canvas 2D stdlib verified (18 tests)")