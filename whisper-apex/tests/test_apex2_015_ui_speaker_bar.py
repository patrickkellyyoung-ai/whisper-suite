"""Tests for APEX2-015: Active Speaker picker & live memory counters UI."""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from apex.personas_v2.ui_speaker_bar import (  # noqa: E402
    PersonaBadge,
    SpeakerBarError,
    SpeakerBarState,
    apply_event,
    render_component,
    render_css,
    render_js,
    render_speaker_bar,
)


def _state():
    return SpeakerBarState.from_personas([
        {"persona_id": "arch", "display_name": "Architect", "model_label": "llama3-8b"},
        {"persona_id": "sec", "display_name": "Sentinel", "model_label": "qwen-4b"},
        {"persona_id": "ux", "display_name": "Lyra"},
    ])


def test_from_personas_and_snapshot():
    state = _state()
    snap = state.snapshot()
    assert snap["active_speaker"] == "arch"
    assert snap["total_memories"] == 0
    assert [p["persona_id"] for p in snap["personas"]] == ["arch", "sec", "ux"]
    assert snap["personas"][0]["speaking"] is True
    assert snap["personas"][1]["speaking"] is False
    assert snap["personas"][0]["model_label"] == "llama3-8b"
    colors = {p["color"] for p in snap["personas"]}
    assert len(colors) == 3


def test_active_speaker_pick_and_rotation():
    state = _state()
    assert state.set_active_speaker("sec").persona_id == "sec"
    assert state.active_speaker == "sec"
    assert state.pick_next() == "ux"
    assert state.pick_next() == "arch"
    assert state.pick_next(-1) == "ux"
    assert state.snapshot()["active_speaker"] == "ux"
    try:
        state.set_active_speaker("ghost")
        raise AssertionError("expected unknown persona")
    except SpeakerBarError:
        pass


def test_memory_counter_mutations_and_events():
    state = _state()
    for _ in range(4):
        apply_event(state, {"type": "memory.added", "persona_id": "arch"})
    assert state._find("arch").memory_count == 4
    p = apply_event(state, {"type": "memory.added", "persona_id": "arch", "delta": 2})
    assert p == {"type": "memory", "persona_id": "arch", "memory_count": 6}
    p2 = apply_event(state, {"type": "memory.set", "persona_id": "sec", "count": 5})
    assert p2 == {"type": "memory", "persona_id": "sec", "memory_count": 5}
    assert state.snapshot()["total_memories"] == 11
    assert state.increment_memory("ux", 3).memory_count == 3
    try:
        state.increment_memory("ux", -1)
        raise AssertionError("expected negative delta error")
    except SpeakerBarError:
        pass
    try:
        state.set_memory_count("ux", -2)
        raise AssertionError("expected negative count error")
    except SpeakerBarError:
        pass


def test_dynamic_personas_and_fallback_active():
    state = _state()
    state.set_active_speaker("sec")
    apply_event(state, {"type": "persona.added", "persona": {"persona_id": "ops", "display_name": "Ops Bot"}})
    assert [b.persona_id for b in state.personas][-1] == "ops"
    patch = apply_event(state, {"type": "persona.removed", "persona_id": "ops"})
    assert patch["type"] == "persona_removed" and patch["persona_id"] == "ops"
    # Removing the active speaker falls back to the first persona
    state.remove_persona("sec")
    assert state.active_speaker == "arch"
    assert [b.persona_id for b in state.personas] == ["arch", "ux"]
    try:
        state.remove_persona("ghost")
        raise AssertionError("expected error")
    except SpeakerBarError:
        pass
    try:
        state.add_persona("arch")
        raise AssertionError("expected duplicate error")
    except SpeakerBarError:
        pass
    try:
        state.remove_persona("arch")
        state.remove_persona("ux")
        raise AssertionError("expected cannot remove last persona")
    except SpeakerBarError:
        pass


def test_render_html_structure_and_escaping():
    state = SpeakerBarState.from_personas([
        {"persona_id": 'evil" onclick="x', "display_name": '<script>alert(1)</script>'},
    ])
    state.set_memory_count('evil" onclick="x', 2)
    html = render_speaker_bar(state)
    assert "<script>" not in html
    assert "&lt;script&gt;alert(1)&lt;/script&gt;" in html
    assert 'onclick="x' not in html
    assert "aria-selected=\"true\"" in html
    assert 'role="tablist"' in html
    assert 'aria-label="Active speaker picker"' in html
    assert 'data-total-memories="2"' in html
    assert "2 memories" in html
    assert "sb-avatar" in html and ">?</span>" not in html

    s = _state()
    html2 = render_speaker_bar(s)
    assert html2.count('role="tab"') == 3
    assert html2.count('aria-selected="true"') == 1
    assert 'class="sb-persona sb-active"' in html2
    assert 'data-persona="arch"' in html2
    assert 'title="Model">llama3-8b' in html2
    compact = render_speaker_bar(s, compact=True)
    assert "sb-model" not in compact
    assert 'data-count-for="arch"' in html2 and ">0</span>" in html2


def test_bundle_css_js():
    state = _state()
    bundle = render_component(state)
    assert bundle.startswith("<style>")
    assert "<script>" in bundle and "</script>" in bundle
    assert "ApexSpeakerBar" in bundle
    assert 'role="tablist"' in bundle
    no_js = render_component(state, include_js=False)
    assert "<script>" not in no_js and 'role="tablist"' in no_js
    css = render_css()
    assert ".sb-bar" in css and ".sb-active" in css and ".sb-count" in css
    js = render_js()
    for token in ("apex:memory", "apex:speaker-changed", "ArrowRight", "ArrowLeft", "Home", "End", "data-count-for"):
        assert token in js, token


def test_event_errors_and_empty_state():
    state = _state()
    try:
        apply_event(state, {"type": "nope"})
        raise AssertionError("expected unsupported event")
    except SpeakerBarError:
        pass
    try:
        apply_event(state, "not a mapping")
        raise AssertionError("expected mapping error")
    except SpeakerBarError:
        pass
    try:
        SpeakerBarState().pick_next()
        raise AssertionError("expected empty state error")
    except SpeakerBarError:
        pass
    empty_html = render_speaker_bar(SpeakerBarState())
    assert 'data-total-memories="0"' in empty_html and "0 memories" in empty_html
    try:
        SpeakerBarState.from_personas(["a", "a"])
        raise AssertionError("expected duplicate error")
    except SpeakerBarError:
        pass


def test_callable_and_object_personas():
    class P:
        persona_id = "p1"
        display_name = "Person One"
        model_label = "m"

    s = SpeakerBarState.from_personas([P(), "p2"])
    assert [b.persona_id for b in s.personas] == ["p1", "p2"]
    assert s.personas[0].display_name == "Person One"
    assert s.personas[0].model_label == "m"
    assert s.personas[1].display_name == "p2"
    assert isinstance(s.personas[0], PersonaBadge)
    assert s.active_speaker == "p1"


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print("PASS", name)
    print("APEX2-015_PASS: ui_speaker_bar test suite passed")
