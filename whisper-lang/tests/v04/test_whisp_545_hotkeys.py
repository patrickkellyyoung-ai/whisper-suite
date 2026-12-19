"""Real callback, Whisper and browser keyboard acceptance tests."""

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pytest
from playwright.sync_api import sync_playwright

from whisper_lang.ui.hotkeys import KeyboardEvent, emit_hotkey_js, hotkey, parse_shortcut
from whisper_lang.vm.full_runtime import run_whisper_program


def test_exact_native_callback_modifiers_and_suppression():
    calls = []
    binding = hotkey("Control+S", lambda: calls.append("saved"))
    for event in (KeyboardEvent("s"), KeyboardEvent("s", ctrl=True, shift=True),
                  KeyboardEvent("s", ctrl=True, repeat=True),
                  KeyboardEvent("s", ctrl=True, editable=True),
                  KeyboardEvent("s", ctrl=True, is_composing=True)):
        assert not binding.dispatch(event)
        assert not event.default_prevented
    event = KeyboardEvent("S", ctrl=True)
    assert binding.dispatch(event)
    assert event.default_prevented
    assert not binding.dispatch(event)
    assert calls == ["saved"]


def test_repeat_inputs_aliases_and_callback_errors():
    calls = []
    binding = hotkey("Cmd+Space", lambda: calls.append("space"),
                     allow_repeat=True, allow_in_inputs=True)
    assert binding.dispatch(KeyboardEvent(" ", meta=True, repeat=True, editable=True))
    assert calls == ["space"]
    assert parse_shortcut("Alt+Plus") == (frozenset({"alt"}), "+")
    assert parse_shortcut("Shift+F12") == (frozenset({"shift"}), "f12")
    def fail():
        raise RuntimeError("save failed")
    with pytest.raises(RuntimeError, match="save failed"):
        hotkey("Escape", fail).dispatch(KeyboardEvent("Esc"))


@pytest.mark.parametrize("shortcut", ["", "Ctrl+", "Ctrl+Ctrl+S", "Ctrl+Control+S", "Magic+S", "Ctrl", "F99"])
def test_invalid_shortcuts(shortcut):
    with pytest.raises(ValueError):
        hotkey(shortcut, lambda: None)


def test_invalid_callbacks_and_options():
    with pytest.raises(TypeError):
        hotkey("Ctrl+S", None)
    with pytest.raises(TypeError):
        hotkey("Ctrl+S", lambda: None, allow_repeat="yes")
    with pytest.raises(ValueError):
        emit_hotkey_js("Ctrl+S", "save(); injected()")


def test_real_browser_keyboard_and_unbinding():
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(channel="msedge", headless=True)
        try:
            page = browser.new_page()
            page.set_content('<p>Keyboard host</p><input id="entry">')
            # Playwright auto-invokes function-valued results, including disposers.
            page.evaluate("() => { window.saved = 0; window.save = () => { window.saved += 1; }; }")
            page.evaluate("() => { window.unbind = " + emit_hotkey_js("Ctrl+S", "window.save") + "; }")
            page.keyboard.press("Control+s")
            assert page.evaluate("window.saved") == 1
            page.evaluate("window.unbind()")
            page.evaluate("() => { window.unbind = " + emit_hotkey_js("Ctrl+Alt+S", "window.save") + "; }")
            page.keyboard.press("Control+Alt+Shift+s")
            assert page.evaluate("window.saved") == 1
            page.locator("input").focus()
            page.keyboard.press("Control+Alt+s")
            assert page.evaluate("window.saved") == 1
            page.locator("p").evaluate("el => { el.tabIndex = -1; el.focus(); }")
            page.keyboard.down("Control")
            page.keyboard.down("Alt")
            page.keyboard.down("s")
            page.keyboard.down("s")
            page.keyboard.up("s")
            page.keyboard.up("Alt")
            page.keyboard.up("Control")
            assert page.evaluate("window.saved") == 2
            page.evaluate("window.unbind()")
            page.keyboard.press("Control+Alt+s")
            assert page.evaluate("window.saved") == 2
        finally:
            browser.close()


def test_native_whisper_callback():
    source = (
        "import std.ui as ui\n"
        "fn save():\n"
        '    print("ACTUAL_SAVE_CALLBACK")\n'
        "fn main():\n"
        '    let binding = ui.hotkey("Ctrl+S", save)\n'
        '    let event = ui.KeyboardEvent("s", ctrl=True)\n'
        "    binding.dispatch(event)\n"
        "    return event.default_prevented\n"
    )
    result, output, _ = run_whisper_program(source, capture_stdout=True)
    assert result is True
    assert output == ["ACTUAL_SAVE_CALLBACK"]
