"""Sidebar Recent Open Rooms quick-resume panel for the Whisper APEX v2.0 Web UI.

Provides:
  * ``RoomEntry``        - one open room (id, name, persona count, preview, last activity)
  * ``RecentRoomsState`` - recency-ordered list of open rooms with open/touch/close/archive
  * ``apply_room_event`` - applies room.opened / room.touched / room.closed / room.renamed events
  * ``render_recent_rooms`` - server-rendered accessible HTML sidebar panel
  * ``render_css`` / ``render_js`` / ``render_component`` - drop-in Web UI bundle

Clicking a room dispatches an ``apex:room-resume`` CustomEvent so the host app
can reopen the room, and ``room.closed`` removes it from the panel. All
room-supplied strings are HTML-escaped.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from html import escape
import json
import threading
import time
from typing import Any, Dict, List, Mapping, Optional, Sequence

TOKEN = "APEX2-024_OK"


class RecentRoomsError(ValueError):
    """Raised for invalid recent-rooms state or events."""


def _relative_time(ts: float, now: float) -> str:
    delta = max(0.0, float(now) - float(ts))
    if delta < 60:
        return "just now"
    if delta < 3600:
        return f"{int(delta // 60)}m ago"
    if delta < 86400:
        return f"{int(delta // 3600)}h ago"
    return f"{int(delta // 86400)}d ago"


@dataclass
class RoomEntry:
    room_id: str
    name: str
    last_active_at: float = field(default_factory=time.time)
    persona_count: int = 0
    message_count: int = 0
    preview: str = ""
    unread: int = 0
    color: str = "#5B8DEF"

    def to_dict(self) -> Dict[str, Any]:
        return {
            "room_id": self.room_id,
            "name": self.name,
            "last_active_at": float(self.last_active_at),
            "persona_count": int(self.persona_count),
            "message_count": int(self.message_count),
            "preview": self.preview,
            "unread": int(self.unread),
            "color": self.color,
        }


class RecentRoomsState:
    """Thread-safe recent-open-rooms list ordered by last activity."""

    def __init__(self, max_rooms: int = 8) -> None:
        if max_rooms < 1:
            raise RecentRoomsError("max_rooms must be >= 1")
        self.max_rooms = int(max_rooms)
        self._rooms: Dict[str, RoomEntry] = {}
        self._active_room_id: Optional[str] = None
        self._lock = threading.RLock()
        self.updated_at = time.time()

    # ---- lifecycle ------------------------------------------------------
    def open_room(
        self,
        room_id: str,
        name: Optional[str] = None,
        persona_count: int = 0,
        message_count: int = 0,
        preview: str = "",
        color: str = "#5B8DEF",
        now: Optional[float] = None,
    ) -> RoomEntry:
        rid = str(room_id or "").strip()
        if not rid:
            raise RecentRoomsError("room_id must be non-empty")
        if persona_count < 0 or message_count < 0:
            raise RecentRoomsError("persona_count/message_count must be >= 0")
        now = float(now if now is not None else time.time())
        with self._lock:
            existing = self._rooms.get(rid)
            if existing is not None:
                if name is not None:
                    existing.name = str(name)
                existing.last_active_at = now
                existing.persona_count = int(persona_count or existing.persona_count)
                existing.message_count = int(message_count or existing.message_count)
                if preview:
                    existing.preview = str(preview)
                existing.unread = 0
            else:
                existing = RoomEntry(
                    room_id=rid,
                    name=str(name or rid),
                    last_active_at=now,
                    persona_count=int(persona_count),
                    message_count=int(message_count),
                    preview=str(preview),
                    unread=0,
                    color=str(color or "#5B8DEF"),
                )
                self._rooms[rid] = existing
            self._active_room_id = rid
            self._prune()
            self.updated_at = now
            return existing

    def touch_room(
        self,
        room_id: str,
        persona_count: Optional[int] = None,
        message_count: Optional[int] = None,
        preview: Optional[str] = None,
        unread: Optional[int] = None,
        now: Optional[float] = None,
    ) -> RoomEntry:
        rid = str(room_id or "").strip()
        with self._lock:
            entry = self._require(rid)
            entry.last_active_at = float(now if now is not None else time.time())
            if persona_count is not None:
                if persona_count < 0:
                    raise RecentRoomsError("persona_count must be >= 0")
                entry.persona_count = int(persona_count)
            if message_count is not None:
                if message_count < 0:
                    raise RecentRoomsError("message_count must be >= 0")
                entry.message_count = int(message_count)
            if preview is not None:
                entry.preview = str(preview)
            if unread is not None:
                if unread < 0:
                    raise RecentRoomsError("unread must be >= 0")
                entry.unread = int(unread)
            self._prune()
            self.updated_at = entry.last_active_at
            return entry

    def rename_room(self, room_id: str, new_name: str) -> RoomEntry:
        name = str(new_name or "").strip()
        if not name:
            raise RecentRoomsError("new_name must be non-empty")
        with self._lock:
            entry = self._require(room_id)
            entry.name = name
            return entry

    def close_room(self, room_id: str) -> RoomEntry:
        rid = str(room_id or "").strip()
        with self._lock:
            entry = self._require(rid)
            self._rooms.pop(rid, None)
            if self._active_room_id == rid:
                ordered = self._ordered()
                self._active_room_id = ordered[0].room_id if ordered else None
            self.updated_at = time.time()
            return entry

    def clear(self) -> None:
        with self._lock:
            self._rooms.clear()
            self._active_room_id = None
            self.updated_at = time.time()

    # ---- queries --------------------------------------------------------
    def _require(self, room_id: str) -> RoomEntry:
        rid = str(room_id or "").strip()
        if not rid:
            raise RecentRoomsError("room_id must be non-empty")
        entry = self._rooms.get(rid)
        if entry is None:
            raise RecentRoomsError(f"room {room_id!r} is not open")
        return entry

    def _ordered(self) -> List[RoomEntry]:
        return sorted(
            self._rooms.values(),
            key=lambda r: (-r.last_active_at, r.room_id),
        )

    def _prune(self) -> None:
        ordered = self._ordered()
        keep = {r.room_id for r in ordered[: self.max_rooms]}
        for rid in list(self._rooms):
            if rid not in keep:
                self._rooms.pop(rid, None)

    def recent(self, limit: Optional[int] = None) -> List[RoomEntry]:
        with self._lock:
            ordered = self._ordered()
            if limit is not None:
                if limit < 1:
                    raise RecentRoomsError("limit must be >= 1")
                ordered = ordered[: int(limit)]
            return ordered

    @property
    def active_room_id(self) -> Optional[str]:
        return self._active_room_id

    def __len__(self) -> int:
        with self._lock:
            return len(self._rooms)

    def snapshot(self, limit: Optional[int] = None, now: Optional[float] = None) -> Dict[str, Any]:
        current = float(now if now is not None else time.time())
        with self._lock:
            entries = self.recent(limit)
            return {
                "active_room_id": self._active_room_id,
                "max_rooms": self.max_rooms,
                "now": current,
                "rooms": [
                    {**e.to_dict(),
                     "relative_time": _relative_time(e.last_active_at, current),
                     "active": e.room_id == self._active_room_id}
                    for e in entries
                ],
            }

    def to_json(self) -> str:
        return json.dumps(self.snapshot())

    # ---- event application ---------------------------------------------
    def apply_event(self, event: Mapping[str, Any]) -> Dict[str, Any]:
        if not isinstance(event, Mapping):
            raise RecentRoomsError("event must be a mapping")
        kind = event.get("type")
        now = event.get("now")
        if kind == "room.opened":
            entry = self.open_room(
                event.get("room_id"),
                name=event.get("name"),
                persona_count=int(event.get("persona_count", 0) or 0),
                message_count=int(event.get("message_count", 0) or 0),
                preview=str(event.get("preview", "") or ""),
                color=str(event.get("color", "#5B8DEF") or "#5B8DEF"),
                now=now,
            )
            return {"type": "opened", "room_id": entry.room_id,
                    "active_room_id": self._active_room_id}
        if kind == "room.touched":
            entry = self.touch_room(
                event.get("room_id"),
                persona_count=event.get("persona_count"),
                message_count=event.get("message_count"),
                preview=event.get("preview"),
                unread=event.get("unread"),
                now=now,
            )
            return {"type": "touched", "room_id": entry.room_id}
        if kind == "room.closed":
            entry = self.close_room(event.get("room_id"))
            return {"type": "closed", "room_id": entry.room_id,
                    "active_room_id": self._active_room_id}
        if kind == "room.renamed":
            entry = self.rename_room(event.get("room_id"), event.get("name"))
            return {"type": "renamed", "room_id": entry.room_id, "name": entry.name}
        if kind == "resume":
            rid = str(event.get("room_id") or "").strip()
            with self._lock:
                entry = self._require(rid)
                entry.last_active_at = float(now if now is not None else time.time())
                entry.unread = 0
                self._active_room_id = rid
                self._prune()
            return {"type": "resumed", "room_id": rid}
        raise RecentRoomsError(f"unsupported event type: {kind!r}")


def _initials(name: str) -> str:
    parts = [p for p in name.strip().split() if p]
    if not parts:
        return "?"
    if len(parts) == 1:
        return parts[0][:2].upper()
    return (parts[0][0] + parts[-1][0]).upper()


def render_recent_rooms(
    state: RecentRoomsState,
    *,
    limit: Optional[int] = None,
    now: Optional[float] = None,
    title: str = "Recent rooms",
) -> str:
    """Render the sidebar panel as accessible HTML."""
    snap = state.snapshot(limit=limit, now=now)
    rooms = snap["rooms"]
    items: List[str] = []
    for room in rooms:
        rid = escape(room["room_id"], quote=True)
        name = escape(room["name"], quote=True)
        preview = escape(room["preview"], quote=True)
        rel = escape(room["relative_time"], quote=True)
        color = escape(room["color"], quote=True)
        active = room["active"]
        unread = int(room["unread"])
        unread_html = (
            f'<span class="rr-unread" aria-label="{unread} unread">{unread}</span>'
            if unread > 0 else ""
        )
        preview_html = (
            f'<span class="rr-preview">{preview}</span>' if preview else ""
        )
        items.append(
            f'<li><button type="button" class="rr-room{" rr-active" if active else ""}" '
            f'data-room-id="{rid}" data-color="{color}" '
            f'style="--rr-color:{color}" '
            f'aria-current="{"true" if active else "false"}" '
            f'title="Resume {name}">'
            f'<span class="rr-avatar" aria-hidden="true">{escape(_initials(room["name"]))}</span>'
            f'<span class="rr-meta">'
            f'<span class="rr-name">{name}{unread_html}</span>'
            f'<span class="rr-sub">'
            f'<span class="rr-personas" aria-label="{int(room["persona_count"])} personas">'
            f'{int(room["persona_count"])}p</span>'
            f'<span class="rr-time">{rel}</span></span>'
            f'{preview_html}'
            f'</span>'
            f'<span class="rr-resume" aria-hidden="true">&#9654;</span>'
            f'</button></li>'
        )
    if not items:
        body = (
            '<li class="rr-empty">No open rooms yet. Start a conversation to '
            'see it here for quick resume.</li>'
        )
    else:
        body = "".join(items)
    return (
        f'<aside class="rr-panel" role="navigation" aria-label="{escape(title, quote=True)}" '
        f'data-active-room="{escape(snap["active_room_id"] or "", quote=True)}" '
        f'data-room-count="{len(rooms)}">'
        f'<header class="rr-header"><h2 class="rr-title">{escape(title)}</h2>'
        f'<span class="rr-count" aria-label="{len(rooms)} open rooms">{len(rooms)}</span>'
        f'</header>'
        f'<ul class="rr-list" role="list">{body}</ul>'
        f'</aside>'
    )


def render_css() -> str:
    return """
.rr-panel { width:260px; background:#10141c; color:#e6ecf5; border-right:1px solid #232a38;
  font-family:system-ui,sans-serif; padding:10px; display:flex; flex-direction:column; gap:8px; }
.rr-header { display:flex; align-items:center; justify-content:space-between; }
.rr-title { font-size:12px; letter-spacing:.08em; text-transform:uppercase; color:#9aa7bd; margin:0; }
.rr-count { font-size:11px; padding:1px 7px; border-radius:10px; background:#232a38; color:#cfd8e6; }
.rr-list { list-style:none; margin:0; padding:0; display:flex; flex-direction:column; gap:6px; }
.rr-room { width:100%; display:flex; align-items:center; gap:8px; padding:8px;
  border:1px solid #232a38; border-radius:8px; background:#161b25; color:#e6ecf5;
  cursor:pointer; text-align:left; transition:border-color .15s, background .15s; }
.rr-room:hover { border-color:var(--rr-color); }
.rr-room.rr-active { border-color:var(--rr-color);
  box-shadow:inset 3px 0 0 var(--rr-color); background:#1b2230; }
.rr-room:focus-visible { outline:2px solid var(--rr-color); outline-offset:2px; }
.rr-avatar { width:28px; height:28px; border-radius:8px; display:grid; place-items:center;
  background:var(--rr-color); color:#fff; font-size:11px; font-weight:700; flex:none; }
.rr-meta { display:flex; flex-direction:column; min-width:0; flex:1; gap:2px; }
.rr-name { font-size:13px; font-weight:600; white-space:nowrap; overflow:hidden;
  text-overflow:ellipsis; display:flex; align-items:center; gap:6px; }
.rr-unread { background:#3d6fd8; color:#fff; border-radius:10px; font-size:10px;
  padding:0 5px; line-height:15px; }
.rr-sub { display:flex; gap:8px; font-size:10px; color:#9aa7bd; }
.rr-preview { font-size:11px; color:#7f8ca3; white-space:nowrap; overflow:hidden;
  text-overflow:ellipsis; }
.rr-resume { color:#5c6a82; font-size:10px; flex:none; }
.rr-empty { font-size:12px; color:#7f8ca3; line-height:1.5; padding:8px; }
""".strip()


def render_js() -> str:
    return """
(function () {
  function initRecentRooms(root) {
    if (!root || root.__rrBound) return;
    root.__rrBound = true;
    function resume(btn) {
      var roomId = btn.getAttribute('data-room-id');
      root.querySelectorAll('.rr-room').forEach(function (b) {
        var on = b === btn;
        b.classList.toggle('rr-active', on);
        b.setAttribute('aria-current', on ? 'true' : 'false');
      });
      root.setAttribute('data-active-room', roomId);
      root.dispatchEvent(new CustomEvent('apex:room-resume', {
        bubbles: true, detail: { room_id: roomId }
      }));
    }
    root.querySelectorAll('.rr-room').forEach(function (btn) {
      btn.addEventListener('click', function () { resume(btn); });
    });
    root.addEventListener('apex:rooms-updated', function (ev) {
      var d = ev.detail || {};
      if (d.html) root.outerHTML = d.html;
    });
  }
  window.ApexRecentRooms = {
    init: initRecentRooms,
    initAll: function () { document.querySelectorAll('.rr-panel').forEach(initRecentRooms); }
  };
  if (document.readyState !== 'loading') window.ApexRecentRooms.initAll();
  else document.addEventListener('DOMContentLoaded', window.ApexRecentRooms.initAll);
})();
""".strip()


def render_component(
    state: RecentRoomsState,
    *,
    limit: Optional[int] = None,
    now: Optional[float] = None,
    include_js: bool = True,
) -> str:
    """Full drop-in HTML bundle: markup + scoped styles + resume-event wiring."""
    return (
        f"<style>{render_css()}</style>\n"
        f"{render_recent_rooms(state, limit=limit, now=now)}\n"
        + (f"<script>{render_js()}</script>" if include_js else "")
    )


def main() -> int:
    now = time.time()
    state = RecentRoomsState(max_rooms=4)
    state.open_room("r1", "Database Design", persona_count=3, preview="Should we use WAL?",
                    now=now - 7200)
    state.open_room("r2", "UI Review", persona_count=2, message_count=5,
                    preview="Let's check contrast", now=now - 300)
    state.open_room("r3", "Sprint Planning", persona_count=5, now=now - 86400)

    # Recent rooms are ordered by recency
    assert [r.room_id for r in state.recent()] == ["r2", "r1", "r3"]
    assert state.active_room_id == "r3"

    # Resume marks a room active and clears unread
    state.apply_event({"type": "room.touched", "room_id": "r1", "unread": 4, "now": now})
    assert state.apply_event({"type": "resume", "room_id": "r1", "now": now})["type"] == "resumed"
    assert state.active_room_id == "r1"
    assert state.recent()[0].room_id == "r1"
    assert state.recent()[0].unread == 0

    # Capacity pruning keeps the most recent max_rooms rooms
    for i in range(4, 7):
        state.open_room(f"r{i}", f"Room {i}", now=now - i)
    assert len(state) == 4
    assert "r3" not in {r.room_id for r in state.recent()}

    # Events
    state.apply_event({"type": "room.opened", "room_id": "rX", "name": "X", "persona_count": 1})
    state.apply_event({"type": "room.renamed", "room_id": "rX", "name": "Renamed X"})
    assert state.recent()[0].name == "Renamed X"
    closed = state.apply_event({"type": "room.closed", "room_id": "rX"})
    assert closed["type"] == "closed"

    # Render
    html = render_recent_rooms(state, limit=3, now=now)
    assert 'role="navigation"' in html
    assert 'aria-label="Recent rooms"' in html
    assert html.count('class="rr-room') == 3
    assert 'data-room-id="r1"' in html
    assert 'aria-current="true"' in html
    assert "rr-resume" in html
    assert render_recent_rooms(RecentRoomsState(), now=now).count("rr-empty") == 1
    bundle = render_component(state, now=now)
    assert "<style>" in bundle and "<script>" in bundle
    assert "apex:room-resume" in bundle

    # Escaping
    evil = RecentRoomsState()
    evil.open_room('bad"><script>', '<b>Evil</b>', preview="<img src=x>", now=now)
    safe = render_recent_rooms(evil, now=now)
    assert "<script>" not in safe
    assert "&lt;b&gt;Evil&lt;/b&gt;" in safe
    assert "&lt;img src=x&gt;" in safe

    print(TOKEN)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
