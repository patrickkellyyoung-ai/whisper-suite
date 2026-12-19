"""WHISP-537 acceptance: ui.window desktop & browser host runner.

Run: python tests/v04/test_whisp_537_window.py
"""
from __future__ import annotations

import sys
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from whisper_lang.ui.core import h  # noqa: E402
from whisper_lang.ui.reactive import mount, state  # noqa: E402
from whisper_lang.ui.window import Window, WindowError, window  # noqa: E402


def test_headless_document_structure():
    w = window("My App", 800, 600, content=h("h1", None, "Hello"))
    doc = w.run(host="headless")
    assert doc.startswith("<!DOCTYPE html>")
    assert "<title>My App</title>" in doc
    assert "width:800px" in doc and "height:600px" in doc
    assert "<h1>Hello</h1>" in doc
    assert w.run(host="headless") == doc  # deterministic


def test_defaults_and_validation():
    w = Window()
    assert (w.config.width, w.config.height) == (900, 640)
    for fn in (
        lambda: Window(title=""),
        lambda: Window(title="x", width=0),
        lambda: Window(title="x", height=-3),
        lambda: Window(title="x", width=10.5),
        lambda: Window(title="x", content=42),
        lambda: w.resize(0, 100),
        lambda: w.run(host="vr"),
    ):
        try:
            fn()
        except WindowError:
            pass
        else:
            raise AssertionError("expected WindowError")


def test_resize_reflected():
    w = window("R", 400, 300, content=h("p", None, "x"))
    assert "width:400px" in w.render_html_document()
    w.resize(1024, 768)
    doc = w.render_html_document()
    assert "width:1024px" in doc and "height:768px" in doc


def test_serve_live_reactive_content():
    count = state(0)
    app = mount(lambda: h("div", None, f"count={count.get()}"))
    w = window("Live", 640, 480, content=app)
    with w.run(host="serve", port=0) as server:
        with urllib.request.urlopen(server.url, timeout=10) as resp:
            body1 = resp.read().decode("utf-8")
            assert resp.status == 200 and "count=0" in body1
        with urllib.request.urlopen(server.url + "health", timeout=10) as resp:
            assert resp.read().decode("utf-8") == "ok"
        try:
            urllib.request.urlopen(server.url + "missing", timeout=10)
        except urllib.error.HTTPError as e:
            assert e.code == 404
        else:
            raise AssertionError("expected 404 for unknown path")
        count.set(7)
        with urllib.request.urlopen(server.url, timeout=10) as resp:
            body2 = resp.read().decode("utf-8")
        assert "count=7" in body2  # served document re-renders live
    app.dispose()


def test_serve_static_content_and_close():
    w = window("Static", content=h("p", None, "served"))
    server = w.run(host="serve")
    try:
        assert server.url.startswith("http://127.0.0.1:")
        with urllib.request.urlopen(server.url, timeout=10) as resp:
            assert "served" in resp.read().decode("utf-8")
    finally:
        server.close()
    try:
        urllib.request.urlopen(server.url, timeout=3)
    except Exception:
        pass  # connection refused after close: server really stopped
    else:
        raise AssertionError("expected connection failure after close")


def test_callable_content_mounts_reactively():
    label = state("before")
    w = window("Auto", content=lambda: h("span", None, label.get()))
    assert "before" in w.render_html_document()
    label.set("after")
    assert "after" in w.render_html_document()
    w.close()


def test_desktop_dry_run_report():
    w = window("Desk", 800, 600, content=h("p", None, "desktop text"))
    report = w.run(host="desktop", dry_run=True)
    assert report == {"title": "Desk", "width": 800, "height": 600,
                      "resizable": True, "dry_run": True}, report


def test_title_escaped_in_document():
    w = window("<script>x</script>", content=h("p", None, "ok"))
    doc = w.render_html_document()
    assert "<script>x</script>" not in doc
    assert "&lt;script&gt;" in doc


def test_empty_window_document():
    w = window("Empty")
    doc = w.run()
    assert "<title>Empty</title>" in doc and '<div id="window"></div>' in doc


def main() -> int:
    tests = [v for k, v in sorted(globals().items())
             if k.startswith("test_") and callable(v)]
    for t in tests:
        t()
        print(f"  ok {t.__name__}")
    print(f"WHISP-537 PASS: ui.window ({len(tests)} tests) - headless/serve/desktop hosts")
    print("WHISP537_WINDOW_OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
