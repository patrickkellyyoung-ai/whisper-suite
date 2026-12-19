"""Keyboard shortcuts for the APEX v2.0 Studio room UI.

Implements the room keymap in a testable, framework-free way:

  * ``Enter``            -> send the current message
  * ``Shift+Enter``      -> insert a newline (no send)
  * ``Ctrl/Cmd + 1..9``  -> target persona slot N (by cast order)
  * ``Escape``           -> cancel the active generation / clear target

The same bindings are exported for the browser as a small JS installer that
listens on the composer textarea and dispatches ``apex:send`` and
``apex:target-persona`` CustomEvents on the room root.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from html import escape
import json
from typing import Any, Dict, List, Mapping, Optional, Sequence


class ShortcutError(Exception):
    """Raised for invalid shortcut configuration."""


@dataclass(frozen=True)
class KeyEvent:
    """Normalised subset of a DOM KeyboardEvent."""

    key: str
    ctrl: bool = False
    meta: bool = False
    shift: bool = False
    alt: bool = False
    composing: bool = False
    in_textarea: bool = True

    @property
    def primary_modifier(self) -> bool:
        return self.ctrl or self.meta


@dataclass(frozen=True)
class ShortcutAction:
    name: str
    payload: Dict[str, Any] = field(default_factory=dict)


def normalise_key(key: str) -> str:
    if not isinstance(key, str) or not key:
        raise ShortcutError("key must be a non-empty string")
    if key in (" ", "Spacebar", "Space"):
        return "Space"
    k = key.strip()
    if not k:
        raise ShortcutError("key must not be blank")
    if k in ("Spacebar", "Space"):
        return "Space"
    if k == "Esc":
        return "Escape"
    if k == "Return":
        return "Enter"
    if len(k) == 1:
        return k.upper()
    return k[0].upper() + k[1:]


class RoomShortcuts:
    """Resolves key events into room actions for the current cast."""

    def __init__(self, persona_ids: Sequence[str] = (), *, allow_meta: bool = True) -> None:
        self._personas: List[str] = []
        self._allow_meta = bool(allow_meta)
        for pid in persona_ids:
            self.add_persona(pid)

    @property
    def personas(self) -> List[str]:
        return list(self._personas)

    def add_persona(self, persona_id: str) -> None:
        if not isinstance(persona_id, str) or not persona_id.strip():
            raise ShortcutError("persona_id must be a non-empty string")
        if persona_id in self._personas:
            raise ShortcutError(f"duplicate persona: {persona_id!r}")
        self._personas.append(persona_id)

    def remove_persona(self, persona_id: str) -> None:
        if persona_id not in self._personas:
            raise ShortcutError(f"unknown persona: {persona_id!r}")
        self._personas.remove(persona_id)

    def set_personas(self, persona_ids: Sequence[str]) -> None:
        self._personas = []
        for pid in persona_ids:
            self.add_persona(pid)

    def target_for_slot(self, digit: int) -> Optional[str]:
        if not isinstance(digit, int) or isinstance(digit, bool):
            return None
        if digit < 1 or digit > 9:
            return None
        idx = digit - 1
        return self._personas[idx] if idx < len(self._personas) else None

    def resolve(self, event: KeyEvent | Mapping[str, Any]) -> Optional[ShortcutAction]:
        """Return the action for ``event`` or ``None`` when the key is unbound.

        Unbound keys (typing letters, plain Enter with Shift, etc.) fall through
        to the browser so normal text entry is unaffected.
        """
        if isinstance(event, Mapping):
            ev = KeyEvent(
                key=event.get("key", ""),
                ctrl=bool(event.get("ctrl", event.get("ctrlKey", False))),
                meta=bool(event.get("meta", event.get("metaKey", False))),
                shift=bool(event.get("shift", event.get("shiftKey", False))),
                alt=bool(event.get("alt", event.get("altKey", False))),
                composing=bool(event.get("composing", event.get("isComposing", False))),
                in_textarea=bool(event.get("in_textarea", True)),
            )
        elif isinstance(event, KeyEvent):
            ev = event
        else:
            raise ShortcutError("event must be KeyEvent or mapping")

        if ev.composing:
            return None
        key = normalise_key(ev.key)

        # Never hijack OS/browser primary shortcuts other than our Ctrl/Cmd+1..9.
        if ev.alt:
            return None
        if ev.primary_modifier:
            if self._allow_meta or not ev.meta or ev.ctrl:
                if len(key) == 1 and key.isdigit() and key != "0":
                    slot = int(key)
                    target = self.target_for_slot(slot)
                    if target is not None:
                        return ShortcutAction("target_persona", {"slot": slot, "persona_id": target})
            return None

        if key == "Enter":
            if ev.shift:
                return ShortcutAction("newline")
            return ShortcutAction("send", {"source": "textarea" if ev.in_textarea else "control"})
        if key == "Escape":
            return ShortcutAction("cancel")
        return None


def render_js(persona_ids: Sequence[str] = (), *, root_selector: str = "#room") -> str:
    """Return a drop-in script that wires the room keymap and dispatches events."""
    personas = list(persona_ids)
    return """
(function () {
  var ROOM = %s;
  var PERSONAS = %s;
  function targetFor(slot) { return PERSONAS[slot - 1] || null; }
  function handleKey(ev, root) {
    if (ev.isComposing) return;
    var key = ev.key;
    if (ev.altKey) return;
    if (ev.ctrlKey || ev.metaKey) {
      if (/^[1-9]$/.test(key)) {
        var slot = parseInt(key, 10);
        var pid = targetFor(slot);
        if (pid) {
          ev.preventDefault();
          root.setAttribute('data-target-persona', pid);
          root.dispatchEvent(new CustomEvent('apex:target-persona', {
            bubbles: true, detail: { slot: slot, persona_id: pid }
          }));
        }
      }
      return;
    }
    if (key === 'Enter' && !ev.shiftKey) {
      ev.preventDefault();
      root.dispatchEvent(new CustomEvent('apex:send', {
        bubbles: true, detail: { source: ev.target && ev.target.tagName === 'TEXTAREA' ? 'textarea' : 'control' }
      }));
      return;
    }
    if (key === 'Escape') {
      root.removeAttribute('data-target-persona');
      root.dispatchEvent(new CustomEvent('apex:cancel', { bubbles: true }));
    }
  }
  function install(root) {
    if (!root || root.__apexShortcuts) return;
    root.__apexShortcuts = true;
    root.addEventListener('keydown', function (ev) {
      var editable = ev.target && (ev.target.tagName === 'TEXTAREA' || ev.target.tagName === 'INPUT');
      if (ev.key === 'Enter' && editable) { handleKey(ev, root); return; }
      if (!editable || ev.key === 'Escape' || ev.ctrlKey || ev.metaKey) handleKey(ev, root);
    });
  }
  window.ApexRoomShortcuts = {
    install: install,
    installAll: function () { document.querySelectorAll(%s).forEach(install); },
    targetFor: targetFor,
    personas: function () { return PERSONAS.slice(); },
    setPersonas: function (ids) { PERSONAS = ids.slice(); }
  };
  if (document.readyState !== 'loading') window.ApexRoomShortcuts.installAll();
  else document.addEventListener('DOMContentLoaded', window.ApexRoomShortcuts.installAll);
})();
""" % (
        json.dumps(root_selector),
        json.dumps(personas),
        json.dumps(root_selector),
    )


def render_help(persona_ids: Sequence[str] = ()) -> str:
    """Return a compact accessible shortcut cheat-sheet as HTML."""
    rows = [
        ("Enter", "Send message"),
        ("Shift + Enter", "New line"),
        ("Esc", "Cancel generation"),
    ]
    for idx, pid in enumerate(list(persona_ids)[:9], start=1):
        rows.append((f"Ctrl + {idx}", f"Target {escape(str(pid))}"))
    items = "".join(
        f'<li><kbd>{escape(k)}</kbd> <span>{escape(v)}</span></li>' for k, v in rows
    )
    return f'<aside class="apex-shortcut-help" aria-label="Keyboard shortcuts"><ul>{items}</ul></aside>'


def main() -> int:
    sc = RoomShortcuts(["arch", "sec", "ux", "ops"])

    # Enter sends; Shift+Enter makes a newline; neither fires while composing.
    assert sc.resolve(KeyEvent("Enter")).name == "send"
    assert sc.resolve({"key": "Enter", "shiftKey": True}).name == "newline"
    assert sc.resolve({"key": "Enter", "isComposing": True}) is None
    assert sc.resolve(KeyEvent("Escape")).name == "cancel"

    # Ctrl+1..9 targets cast slots, plain digit types normally.
    a = sc.resolve({"key": "1", "ctrlKey": True})
    assert a.name == "target_persona" and a.payload == {"slot": 1, "persona_id": "arch"}
    assert sc.resolve({"key": "4", "ctrlKey": True}).payload["persona_id"] == "ops"
    assert sc.resolve({"key": "5", "ctrlKey": True}) is None  # empty slot
    assert sc.resolve({"key": "1"}) is None
    assert sc.resolve({"key": "a"}) is None
    assert sc.resolve({"key": "0", "ctrlKey": True}) is None
    # Meta (Cmd) works on macOS
    assert sc.resolve({"key": "2", "metaKey": True}).payload["persona_id"] == "sec"
    # Alt combos are left to the OS; Ctrl+Shift+digit still targets
    assert sc.resolve({"key": "2", "ctrlKey": True, "altKey": True}) is None
    assert sc.resolve({"key": "3", "ctrlKey": True, "shiftKey": True}).payload["persona_id"] == "ux"

    # Dynamic cast changes update the slots
    sc.remove_persona("sec")
    assert sc.resolve({"key": "2", "ctrlKey": True}).payload["persona_id"] == "ux"
    sc.set_personas(["solo"])
    assert sc.resolve({"key": "2", "ctrlKey": True}) is None
    js = render_js(sc.personas)
    for token in ("apex:send", "apex:target-persona", "PERSONAS", "ctrlKey", "metaKey", "isComposing"):
        assert token in js
    help_html = render_help(["arch", "sec"])
    assert "Ctrl + 1" in help_html and "Target arch" in help_html and "<kbd>Enter</kbd>" in help_html

    print("APEX2_025_OK: room keyboard shortcuts verified")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
