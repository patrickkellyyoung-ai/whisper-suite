"""Active Speaker picker & live memory counters for the Whisper APEX v2.0 Web UI.

Provides:
  * ``SpeakerBarState``   - authoritative server-side state for the speaker bar
    (personas, active speaker, per-persona live memory counters, event log)
  * ``apply_event``       - applies bus/store events (memory.added, speaker.changed,
    persona.added, persona.removed) to the state and returns a UI patch
  * ``render_speaker_bar``- server-rendered HTML fragment with accessible buttons,
    keyboard hints and live memory-counter badges
  * ``render_css`` / ``render_js`` / ``render_component`` - drop-in Web UI bundle

The HTML escapes all persona-supplied strings and the JS listens for
``apex:memory`` CustomEvents so counters update live without a full re-render.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from html import escape
import json
import re
import threading
import time
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence


class SpeakerBarError(Exception):
    """Raised for invalid speaker-bar state or events."""


_PALETTE = (
    "#5B8DEF", "#EF6F6C", "#3BB273", "#E2A93B", "#9B7EDE",
    "#2FA7A0", "#D977B8", "#7C8A99", "#C97B3D", "#4C9F70",
)


def _color_for(persona_id: str, index: int) -> str:
    return _PALETTE[index % len(_PALETTE)]


@dataclass
class PersonaBadge:
    persona_id: str
    display_name: str
    color: str
    memory_count: int = 0
    model_label: str = ""
    speaking: bool = False


@dataclass
class SpeakerBarState:
    personas: List[PersonaBadge] = field(default_factory=list)
    active_speaker: Optional[str] = None
    updated_at: float = field(default_factory=time.time)
    _lock: threading.RLock = field(default_factory=threading.RLock, repr=False, compare=False)

    # ------------------------------------------------------------ construction
    @classmethod
    def from_personas(cls, personas: Sequence[Any]) -> "SpeakerBarState":
        state = cls()
        for idx, p in enumerate(personas):
            state.add_persona(p, color=None, select_if_first=(idx == 0))
        if state.personas and state.active_speaker is None:
            state.active_speaker = state.personas[0].persona_id
        return state

    def _find(self, persona_id: str) -> PersonaBadge:
        for badge in self.personas:
            if badge.persona_id == persona_id:
                return badge
        raise SpeakerBarError(f"unknown persona: {persona_id!r}")

    # ------------------------------------------------------------------ mutate
    def add_persona(
        self,
        persona: Any,
        color: Optional[str] = None,
        memory_count: int = 0,
        model_label: str = "",
        select_if_first: bool = False,
    ) -> PersonaBadge:
        if isinstance(persona, str):
            pid, name = persona, persona
        else:
            pid = getattr(persona, "persona_id", None) or (persona.get("persona_id") if isinstance(persona, Mapping) else None)
            name = getattr(persona, "display_name", None) or (
                persona.get("display_name") if isinstance(persona, Mapping) else None
            ) or pid
            if not model_label:
                if isinstance(persona, Mapping):
                    model_label = persona.get("model_label") or persona.get("model") or ""
                else:
                    model_label = getattr(persona, "model_label", "") or getattr(persona, "model", "") or ""
        if not pid:
            raise SpeakerBarError("persona requires non-empty persona_id")
        with self._lock:
            if any(b.persona_id == pid for b in self.personas):
                raise SpeakerBarError(f"duplicate persona: {pid!r}")
            if memory_count < 0:
                raise SpeakerBarError("memory_count must be >= 0")
            badge = PersonaBadge(
                persona_id=str(pid),
                display_name=str(name),
                color=color or _color_for(str(pid), len(self.personas)),
                memory_count=int(memory_count),
                model_label=str(model_label or ""),
                speaking=False,
            )
            self.personas.append(badge)
            if (select_if_first or self.active_speaker is None) and self.active_speaker is None:
                self.active_speaker = badge.persona_id
            self.updated_at = time.time()
            return badge

    def remove_persona(self, persona_id: str) -> PersonaBadge:
        with self._lock:
            badge = self._find(persona_id)
            if len(self.personas) == 1:
                raise SpeakerBarError("cannot remove the last persona")
            self.personas.remove(badge)
            if self.active_speaker == persona_id:
                self.active_speaker = self.personas[0].persona_id
            self.updated_at = time.time()
            return badge

    def set_active_speaker(self, persona_id: str) -> PersonaBadge:
        with self._lock:
            badge = self._find(persona_id)
            self.active_speaker = badge.persona_id
            self.updated_at = time.time()
            return badge

    def pick_next(self, step: int = 1) -> str:
        """Move the active speaker forward/backward (used by arrow-key picker)."""
        with self._lock:
            if not self.personas:
                raise SpeakerBarError("no personas in speaker bar")
            ids = [b.persona_id for b in self.personas]
            if self.active_speaker not in ids:
                self.active_speaker = ids[0]
            idx = (ids.index(self.active_speaker) + int(step)) % len(ids)
            self.active_speaker = ids[idx]
            self.updated_at = time.time()
            return self.active_speaker

    def set_memory_count(self, persona_id: str, count: int) -> PersonaBadge:
        if count < 0:
            raise SpeakerBarError("memory count must be >= 0")
        with self._lock:
            badge = self._find(persona_id)
            badge.memory_count = int(count)
            self.updated_at = time.time()
            return badge

    def increment_memory(self, persona_id: str, delta: int = 1) -> PersonaBadge:
        if delta < 0:
            raise SpeakerBarError("delta must be >= 0")
        with self._lock:
            badge = self._find(persona_id)
            badge.memory_count += int(delta)
            self.updated_at = time.time()
            return badge

    # ---------------------------------------------------------------- snapshot
    def snapshot(self) -> Dict[str, Any]:
        with self._lock:
            return {
                "active_speaker": self.active_speaker,
                "total_memories": sum(b.memory_count for b in self.personas),
                "personas": [
                    {
                        "persona_id": b.persona_id,
                        "display_name": b.display_name,
                        "color": b.color,
                        "memory_count": b.memory_count,
                        "model_label": b.model_label,
                        "speaking": b.persona_id == self.active_speaker,
                    }
                    for b in self.personas
                ],
            }


def apply_event(state: SpeakerBarState, event: Mapping[str, Any]) -> Dict[str, Any]:
    """Apply a live bus/store event and return a patch describing the UI change."""
    if not isinstance(event, Mapping):
        raise SpeakerBarError("event must be a mapping")
    kind = event.get("type")
    if kind == "memory.added":
        pid = event.get("persona_id")
        delta = int(event.get("delta", 1))
        badge = state.increment_memory(str(pid), delta)
        return {"type": "memory", "persona_id": badge.persona_id, "memory_count": badge.memory_count}
    if kind == "memory.set":
        badge = state.set_memory_count(str(event.get("persona_id")), int(event.get("count", 0)))
        return {"type": "memory", "persona_id": badge.persona_id, "memory_count": badge.memory_count}
    if kind == "speaker.changed":
        badge = state.set_active_speaker(str(event.get("persona_id")))
        return {"type": "active", "persona_id": badge.persona_id}
    if kind == "persona.added":
        badge = state.add_persona(
            event.get("persona") if "persona" in event else event,
            color=event.get("color"),
            memory_count=int(event.get("memory_count", 0)),
        )
        return {"type": "persona_added", "persona_id": badge.persona_id}
    if kind == "persona.removed":
        badge = state.remove_persona(str(event.get("persona_id")))
        return {"type": "persona_removed", "persona_id": badge.persona_id, "active_speaker": state.active_speaker}
    raise SpeakerBarError(f"unsupported event type: {kind!r}")


def _initials(name: str) -> str:
    parts = [p for p in re.split(r"\s+", name.strip()) if p]
    if not parts:
        return "?"
    if len(parts) == 1:
        return parts[0][:2].upper()
    return (parts[0][0] + parts[-1][0]).upper()


def render_speaker_bar(state: SpeakerBarState, *, compact: bool = False) -> str:
    """Render the accessible speaker picker + memory-counter bar as HTML."""
    snap = state.snapshot()
    total = snap["total_memories"]
    rows: List[str] = []
    for b in snap["personas"]:
        active = b["speaking"]
        pid = escape(b["persona_id"], quote=True)
        name = escape(b["display_name"], quote=True)
        label = escape(b["model_label"], quote=True)
        color = escape(b["color"], quote=True)
        selected = "true" if active else "false"
        model_html = f'<span class="sb-model" title="Model">{label}</span>' if label and not compact else ""
        rows.append(
            f'<button type="button" class="sb-persona{" sb-active" if active else ""}" '
            f'role="tab" aria-selected="{selected}" data-persona="{pid}" '
            f'data-color="{color}" style="--sb-color:{color}" tabindex="{"0" if active else "-1"}">'
            f'<span class="sb-avatar" aria-hidden="true">{escape(_initials(b["display_name"]))}</span>'
            f'<span class="sb-meta"><span class="sb-name">{name}</span>{model_html}</span>'
            f'<span class="sb-count" data-count-for="{pid}" aria-label="Memories for {name}">'
            f'{b["memory_count"]}</span></button>'
        )
    active_label = escape(state.active_speaker or "", quote=True)
    return (
        f'<div class="sb-bar" role="tablist" aria-label="Active speaker picker" '
        f'data-active-speaker="{active_label}" data-total-memories="{total}">'
        + "".join(rows)
        + f'<span class="sb-total" data-total-counter title="Total memories">{total} memories</span>'
        + "</div>"
    )


def render_css() -> str:
    return """
.sb-bar { display:flex; flex-wrap:wrap; gap:8px; align-items:center; padding:8px;
  background:#141821; border-radius:10px; font-family:system-ui,sans-serif; }
.sb-persona { display:inline-flex; align-items:center; gap:8px; padding:6px 10px;
  border:1px solid #2b3242; border-radius:999px; background:#1c2230; color:#e6ecf5;
  cursor:pointer; transition:border-color .15s, box-shadow .15s; }
.sb-persona:hover { border-color:var(--sb-color); }
.sb-persona.sb-active { border-color:var(--sb-color);
  box-shadow:0 0 0 2px color-mix(in srgb, var(--sb-color) 45%, transparent); }
.sb-persona:focus-visible { outline:2px solid var(--sb-color); outline-offset:2px; }
.sb-avatar { width:24px; height:24px; border-radius:50%; display:grid; place-items:center;
  font-size:11px; font-weight:700; color:#fff; background:var(--sb-color); }
.sb-meta { display:flex; flex-direction:column; line-height:1.1; text-align:left; }
.sb-name { font-size:13px; font-weight:600; }
.sb-model { font-size:10px; color:#9aa7bd; }
.sb-count { min-width:20px; padding:1px 6px; border-radius:10px; background:#2b3242;
  font-size:11px; text-align:center; }
.sb-count.sb-bump { animation:sb-bump .35s ease; }
@keyframes sb-bump { 50% { transform:scale(1.3); background:#3d6fd8; } }
.sb-total { margin-left:auto; font-size:12px; color:#9aa7bd; }
""".strip()


def render_js() -> str:
    return """
(function () {
  function initSpeakerBar(root) {
    if (!root || root.__sbBound) return;
    root.__sbBound = true;
    var tabs = Array.prototype.slice.call(root.querySelectorAll('.sb-persona'));
    function activate(btn, emit) {
      tabs.forEach(function (b) {
        var on = b === btn;
        b.classList.toggle('sb-active', on);
        b.setAttribute('aria-selected', on ? 'true' : 'false');
        b.setAttribute('tabindex', on ? '0' : '-1');
      });
      root.setAttribute('data-active-speaker', btn.getAttribute('data-persona'));
      if (emit) root.dispatchEvent(new CustomEvent('apex:speaker-changed', {
        bubbles: true, detail: { persona_id: btn.getAttribute('data-persona') }
      }));
    }
    tabs.forEach(function (btn, i) {
      btn.addEventListener('click', function () { activate(btn, true); btn.focus(); });
      btn.addEventListener('keydown', function (ev) {
        var next = null;
        if (ev.key === 'ArrowRight' || ev.key === 'ArrowDown') next = tabs[(i + 1) % tabs.length];
        if (ev.key === 'ArrowLeft' || ev.key === 'ArrowUp') next = tabs[(i - 1 + tabs.length) % tabs.length];
        if (ev.key === 'Home') next = tabs[0];
        if (ev.key === 'End') next = tabs[tabs.length - 1];
        if (next) { ev.preventDefault(); activate(next, true); next.focus(); }
      });
    });
    root.addEventListener('apex:memory', function (ev) {
      var d = ev.detail || {};
      var el = root.querySelector('[data-count-for="' + d.persona_id + '"]');
      if (el && typeof d.memory_count === 'number') {
        el.textContent = String(d.memory_count);
        el.classList.remove('sb-bump');
        void el.offsetWidth;
        el.classList.add('sb-bump');
      }
      if (typeof d.total_memories === 'number') {
        root.setAttribute('data-total-memories', String(d.total_memories));
        var t = root.querySelector('[data-total-counter]');
        if (t) t.textContent = d.total_memories + ' memories';
      }
    });
  }
  window.ApexSpeakerBar = { init: initSpeakerBar,
    initAll: function () { document.querySelectorAll('.sb-bar').forEach(initSpeakerBar); } };
  if (document.readyState !== 'loading') window.ApexSpeakerBar.initAll();
  else document.addEventListener('DOMContentLoaded', window.ApexSpeakerBar.initAll);
})();
""".strip()


def render_component(state: SpeakerBarState, *, compact: bool = False, include_js: bool = True) -> str:
    """Full drop-in HTML bundle: markup + scoped styles + live event wiring."""
    return (
        f"<style>{render_css()}</style>\n"
        f"{render_speaker_bar(state, compact=compact)}\n"
        + (f"<script>{render_js()}</script>" if include_js else "")
    )


def main() -> int:
    state = SpeakerBarState.from_personas([
        {"persona_id": "arch", "display_name": "Architect", "model_label": "llama3-8b"},
        {"persona_id": "sec", "display_name": "Sentinel", "model_label": "qwen-4b"},
        {"persona_id": "ux", "display_name": "Lyra"},
    ])
    assert state.active_speaker == "arch"
    assert state.pick_next() == "sec"
    assert state.pick_next(-1) == "arch"
    assert state.pick_next(-1) == "ux"

    for _ in range(3):
        apply_event(state, {"type": "memory.added", "persona_id": "arch"})
    patch = apply_event(state, {"type": "speaker.changed", "persona_id": "sec"})
    assert patch == {"type": "active", "persona_id": "sec"}
    apply_event(state, {"type": "memory.set", "persona_id": "ux", "count": 7})
    snap = state.snapshot()
    assert snap["active_speaker"] == "sec"
    assert snap["total_memories"] == 10
    counts = {p["persona_id"]: p["memory_count"] for p in snap["personas"]}
    assert counts == {"arch": 3, "sec": 0, "ux": 7}

    html = render_speaker_bar(state)
    assert 'aria-selected="true"' in html
    assert 'data-active-speaker="sec"' in html
    assert 'data-total-memories="10"' in html
    assert 'data-count-for="ux"' in html and ">7</span>" in html
    assert "10 memories" in html
    bundle = render_component(state)
    assert "<style>" in bundle and "<script>" in bundle and "apex:memory" in bundle

    apply_event(state, {"type": "persona.added", "persona": {"persona_id": "ops", "display_name": "Ops"}})
    assert any(p.persona_id == "ops" for p in state.personas)
    apply_event(state, {"type": "persona.removed", "persona_id": "ops"})

    print("APEX2_015_OK: speaker bar picker and live memory counters verified")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
