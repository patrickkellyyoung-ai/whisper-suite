"""Tests for APEX2-025: Keyboard shortcuts (Enter send, Ctrl+1..9 target persona)."""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from apex.personas_v2.room_shortcuts import (  # noqa: E402
    KeyEvent,
    RoomShortcuts,
    ShortcutAction,
    ShortcutError,
    normalise_key,
    render_help,
    render_js,
)


def test_normalise_key():
    assert normalise_key("Enter") == "Enter"
    assert normalise_key("Return") == "Enter"
    assert normalise_key("Esc") == "Escape"
    assert normalise_key(" ") == "Space"
    assert normalise_key("a") == "A"
    assert normalise_key("ArrowUp") == "ArrowUp"
    try:
        normalise_key("")
        raise AssertionError("expected error")
    except ShortcutError:
        pass


def test_enter_shift_enter_and_composing():
    sc = RoomShortcuts(["a"])
    act = sc.resolve(KeyEvent("Enter"))
    assert isinstance(act, ShortcutAction) and act.name == "send"
    assert act.payload == {"source": "textarea"}
    assert sc.resolve({"key": "Enter", "in_textarea": False}).payload == {"source": "control"}
    assert sc.resolve(KeyEvent("Enter", shift=True)).name == "newline"
    assert sc.resolve(KeyEvent("Enter", composing=True)) is None
    assert sc.resolve({"key": "Enter", "isComposing": True}) is None
    assert sc.resolve(KeyEvent("Escape")).name == "cancel"


def test_ctrl_digit_targets_slot_and_bounds():
    sc = RoomShortcuts(["a", "b", "c", "d", "e"])
    for i, pid in enumerate("abcde", start=1):
        act = sc.resolve({"key": str(i), "ctrlKey": True})
        assert act.name == "target_persona"
        assert act.payload == {"slot": i, "persona_id": pid}
    assert sc.resolve({"key": "6", "ctrlKey": True}) is None
    assert sc.resolve({"key": "1"}) is None
    assert sc.resolve({"key": "0", "ctrlKey": True}) is None
    # Non-digits with ctrl are not intercepted
    assert sc.resolve({"key": "k", "ctrlKey": True}) is None
    # alt combinations are ignored
    assert sc.resolve({"key": "1", "ctrlKey": True, "altKey": True}) is None
    # Shift doesn't change targeting
    assert sc.resolve({"key": "2", "ctrlKey": True, "shiftKey": True}).payload["persona_id"] == "b"


def test_meta_shortcut_and_allow_meta_false():
    sc = RoomShortcuts(["a", "b"])
    assert sc.resolve({"key": "2", "metaKey": True}).payload["persona_id"] == "b"
    no_meta = RoomShortcuts(["a", "b"], allow_meta=False)
    assert no_meta.resolve({"key": "1", "metaKey": True}) is None
    assert no_meta.resolve({"key": "1", "ctrlKey": True}).payload["persona_id"] == "a"


def test_plain_typing_passes_through():
    sc = RoomShortcuts(["a"])
    for key in ("a", "Z", "1", "Backspace", "Tab", " "):
        assert sc.resolve({"key": key}) is None
    assert sc.resolve({"key": "z", "ctrlKey": True}) is None


def test_dynamic_cast_updates_slots():
    sc = RoomShortcuts(["a", "b", "c"])
    sc.remove_persona("b")
    assert sc.personas == ["a", "c"]
    assert sc.resolve({"key": "2", "ctrlKey": True}).payload["persona_id"] == "c"
    assert sc.resolve({"key": "3", "ctrlKey": True}) is None
    sc.add_persona("d")
    assert sc.resolve({"key": "3", "ctrlKey": True}).payload["persona_id"] == "d"
    sc.set_personas(["only"])
    assert sc.target_for_slot(1) == "only"
    assert sc.target_for_slot(2) is None
    assert sc.target_for_slot(0) is None
    assert sc.target_for_slot(10) is None


def test_configuration_validation():
    for fn in (
        lambda: RoomShortcuts(["a", "a"]),
        lambda: RoomShortcuts([""]),
        lambda: RoomShortcuts(["a"]).remove_persona("ghost"),
        lambda: RoomShortcuts(["a"]).add_persona("  "),
        lambda: RoomShortcuts(["a"]).resolve("not a key event"),
        lambda: RoomShortcuts(["a"]).resolve(KeyEvent("")),
    ):
        try:
            fn()
            raise AssertionError("expected ShortcutError")
        except ShortcutError:
            pass


def test_js_renderer_and_help():
    js = render_js(["arch", "sec"], root_selector="#studio")
    assert '"#studio"' in js
    assert '["arch", "sec"]' in js
    for token in ("apex:send", "apex:target-persona", "apex:cancel", "ctrlKey", "metaKey", "isComposing", "ApexRoomShortcuts"):
        assert token in js, token
    js2 = render_js(["<x>"])
    assert '"<x>"' in js2  # embedded safely as a JSON string literal
    help_html = render_help(["arch", "sec", "ux"])
    assert "Enter" in help_html and "Shift + Enter" in help_html and "Esc" in help_html
    assert "Ctrl + 1" in help_html and "Target arch" in help_html
    assert "Ctrl + 3" in help_html and "Target ux" in help_html
    # Only first 9 personas get number shortcuts in help
    many = list("abcdefghijk")
    h = render_help(many)
    assert "Ctrl + 9" in h and "Ctrl + 10" not in h


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print("PASS", name)
    print("APEX2-025_PASS: room_shortcuts test suite passed")
