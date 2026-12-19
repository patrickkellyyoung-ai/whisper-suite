"""Apply emitted CSS in real Edge, not a simulated browser."""

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pytest
from playwright.sync_api import Error, sync_playwright

from whisper_lang.stdlib.dom_css import (
    emit_inject_css_js, emit_remove_css_js, inject_css, remove_css,
)
from whisper_lang.stdlib.dom_lib import Document
from whisper_lang.vm.full_runtime import run_whisper_program


@pytest.fixture
def page():
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(channel="msedge", headless=True)
        try:
            page = browser.new_page()
            page.set_content('<p class="headline">Actual browser</p>')
            yield page
        finally:
            browser.close()


def test_dom_replace_remove_and_nonce():
    document = Document.from_html("<html><head></head><body><p>Hello</p></body></html>")
    node = inject_css(document, "p { color: red; }", nonce="allowed")
    assert node.parent.tag == "head"
    assert node.get_attribute("nonce") == "allowed"
    assert inject_css(document, "p { color: blue; }") is node
    assert node.text_content == "p { color: blue; }"
    assert len(document.select("style")) == 1
    assert remove_css(document)
    assert not remove_css(document)
    assert document.select("style") == []


def test_real_browser_computed_style_update_and_removal(page):
    baseline = page.locator(".headline").evaluate("el => getComputedStyle(el).color")
    page.evaluate(emit_inject_css_js(".headline { color: rgb(12, 34, 56); }", nonce="test-nonce"))
    assert page.locator(".headline").evaluate("el => getComputedStyle(el).color") == "rgb(12, 34, 56)"
    assert page.locator("#whisper-style").evaluate("el => el.nonce") == "test-nonce"
    page.evaluate(emit_inject_css_js(".headline { color: rgb(70, 80, 90); }"))
    assert page.locator("style").count() == 1
    assert page.locator(".headline").evaluate("el => getComputedStyle(el).color") == "rgb(70, 80, 90)"
    assert page.evaluate(emit_remove_css_js()) is True
    assert page.evaluate(emit_remove_css_js()) is False
    assert page.locator(".headline").evaluate("el => getComputedStyle(el).color") == baseline


def test_css_text_is_not_html_or_javascript(page):
    css = '/* </style><script>window.injected = true</script> */\n.headline { color: rgb(1, 2, 3); }'
    style_id = 'theme " <&'
    page.evaluate(emit_inject_css_js(css, style_id))
    assert page.locator(".headline").evaluate("el => getComputedStyle(el).color") == "rgb(1, 2, 3)"
    assert page.evaluate("window.injected === undefined") is True
    assert page.locator("script").count() == 0
    assert page.locator("style").text_content() == css
    assert page.evaluate(emit_remove_css_js(style_id)) is True


def test_collisions_are_explicit_in_dom_and_browser(page):
    document = Document.from_html('<div id="whisper-style"></div>')
    with pytest.raises(ValueError, match="non-style"):
        inject_css(document, "p { color: red; }")
    with pytest.raises(ValueError, match="non-style"):
        remove_css(document)
    page.set_content('<div id="whisper-style"></div>')
    with pytest.raises(Error, match="non-style"):
        page.evaluate(emit_inject_css_js("p { color: red; }"))
    with pytest.raises(Error, match="non-style"):
        page.evaluate(emit_remove_css_js())
    assert page.locator("div").count() == 1


@pytest.mark.parametrize("kwargs,error", [
    ({"css": None}, TypeError), ({"css": "p{}", "style_id": ""}, ValueError),
    ({"css": "p{}", "style_id": "bad\0id"}, ValueError),
    ({"css": "p{}", "nonce": 123}, TypeError),
])
def test_invalid_inputs(kwargs, error):
    with pytest.raises(error):
        emit_inject_css_js(**kwargs)
    with pytest.raises(error):
        inject_css(Document(), **kwargs)


def test_native_whisper_dom_integration():
    source = (
        "import std.dom as dom\n"
        "fn main():\n"
        "    let document = dom.Document()\n"
        '    let style = dom.inject_css(document, "p { color: red; }")\n'
        "    return style.text_content\n"
    )
    result, _, _ = run_whisper_program(source, capture_stdout=True)
    assert result == "p { color: red; }"
