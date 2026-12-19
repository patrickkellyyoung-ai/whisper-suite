"""WHISP-558 acceptance: ui.test_render component test harness.

Run: python tests/v04/test_whisp_558_test_harness.py
"""
from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from whisper_lang.ui.core import h  # noqa: E402
from whisper_lang.ui.test_harness import test_render as ui_test_render  # noqa: E402


def Badge(props):
    return h("span", {"className": "badge " + props.get("kind", "info")},
             props.get("children", ()))


def sample():
    return h("div", {"id": "app"},
             h("h1", None, "Hello Ada"),
             h(Badge, {"kind": "primary"}, "new"),
             h("ul", None, h("li", None, "one"), h("li", None, "two")))


def expect_assertion(fn, needle=""):
    try:
        fn()
    except AssertionError as e:
        if needle:
            assert needle in str(e), str(e)
        return
    raise AssertionError("expected AssertionError")


def test_render_resolves_components():
    r = ui_test_render(sample())
    assert r.find_one(".badge").tag == "span"
    assert r.find_one("span.primary") is not None
    assert r.exists("h1") and not r.exists("table")
    r2 = ui_test_render(lambda: h("p", None, "fn"))
    assert r2.text() == "fn"
    r3 = ui_test_render(Badge)
    assert r3.find_one(".badge") is not None


def test_text_and_html_assertions():
    r = ui_test_render(sample())
    r.assert_text_contains("Hello Ada")
    r.assert_text_equals("Hello Adanewonetwo")  # textContent-style concatenation
    r.assert_html_contains('<li>one</li>')
    expect_assertion(lambda: r.assert_text_contains("missing"), "missing")
    expect_assertion(lambda: r.assert_text_equals("nope"), "nope")
    expect_assertion(lambda: r.assert_html_contains("<table>"))


def test_find_selectors_and_attr():
    r = ui_test_render(sample())
    assert len(r.find("li")) == 2
    assert r.find_one("#app").tag == "div"
    assert r.attr("#app", "id") == "app"
    assert r.attr("span", "className") == "badge primary"
    expect_assertion(lambda: r.attr("#ghost", "id"), "#ghost")
    assert r.count("li") == 2 and r.count("div") == 1


def test_exists_and_count_assertions():
    r = ui_test_render(sample())
    r.assert_exists("ul").assert_count("li", 2).assert_count("h1", 1)
    expect_assertion(lambda: r.assert_exists("table"), "table")
    expect_assertion(lambda: r.assert_count("li", 5), "5")


def test_snapshot_exact_and_diff_on_mismatch():
    r = ui_test_render(h("p", {"className": "x"}, "hi"))
    expected = "<p className='x'>\n  'hi'\n</p>"
    assert r.snapshot() == expected, r.snapshot()
    r.assert_snapshot(expected)
    expect_assertion(lambda: r.assert_snapshot("<p>\n  'bye'\n</p>"), "snapshot mismatch")
    # mismatch message carries a unified diff with both lines
    try:
        r.assert_snapshot("<p>\n  'bye'\n</p>")
    except AssertionError as e:
        assert "-  'bye'" in str(e) and "+  'hi'" in str(e)


def test_snapshot_file_roundtrip_and_update():
    with tempfile.TemporaryDirectory() as td:
        path = Path(td) / "snap" / "greeting.txt"
        r = ui_test_render(h("p", None, "v1"))
        r.assert_matches_snapshot_file(path)          # creates golden
        assert path.is_file() and "v1" in path.read_text(encoding="utf-8")
        r.assert_matches_snapshot_file(path)          # matches
        r2 = ui_test_render(h("p", None, "v2"))
        expect_assertion(lambda: r2.assert_matches_snapshot_file(path), "snapshot file mismatch")
        r2.assert_matches_snapshot_file(path, update=True)  # rewrite golden
        r2.assert_matches_snapshot_file(path)
        # env var also updates
        os.environ["UI_UPDATE_SNAPSHOTS"] = "1"
        try:
            ui_test_render(h("p", None, "v3")).assert_matches_snapshot_file(path)
        finally:
            del os.environ["UI_UPDATE_SNAPSHOTS"]
        assert "v3" in path.read_text(encoding="utf-8")


def test_html_escaping_visible():
    r = ui_test_render(h("p", None, "<b>not bold</b>"))
    assert "<b>not bold</b>" not in r.html()
    assert "&lt;b&gt;" in r.html()
    assert r.text() == "<b>not bold</b>"


def test_bad_input_raises():
    for bad in (42, None, ["x"]):
        try:
            ui_test_render(bad)
        except TypeError:
            pass
        else:
            raise AssertionError(f"expected TypeError for {bad!r}")


def main() -> int:
    tests = [v for k, v in sorted(globals().items())
             if k.startswith("test_") and callable(v)]
    for t in tests:
        t()
        print(f"  ok {t.__name__}")
    print(f"WHISP-558 PASS: ui.test_render ({len(tests)} tests) - no-browser component assertions")
    print("WHISP558_TEST_HARNESS_OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
