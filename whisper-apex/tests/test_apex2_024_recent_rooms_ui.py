"""APEX2-024 acceptance: sidebar Recent Open Rooms quick-resume panel."""
import json
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from apex.personas_v2.recent_rooms_ui import (
    RecentRoomsError, RecentRoomsState, RoomEntry, TOKEN,
    render_component, render_css, render_js, render_recent_rooms,
)


class RecentRoomsUITests(unittest.TestCase):
    def setUp(self):
        self.now = 1_800_000_000.0
        self.state = RecentRoomsState(max_rooms=8)
        self.state.open_room("r1", "Database Design", persona_count=3,
                             preview="Should we use WAL?", now=self.now - 7200)
        self.state.open_room("r2", "UI Review", persona_count=2, message_count=5,
                             preview="Let's check contrast", now=self.now - 300)
        self.state.open_room("r3", "Sprint Planning", persona_count=5, now=self.now - 86400)

    def test_open_and_recency_ordering(self):
        self.assertEqual([r.room_id for r in self.state.recent()], ["r2", "r1", "r3"])
        self.assertEqual(self.state.active_room_id, "r3")
        self.assertEqual(len(self.state), 3)
        entry = self.state.recent()[0]
        self.assertIsInstance(entry, RoomEntry)
        self.assertEqual(entry.name, "UI Review")
        self.assertEqual(entry.message_count, 5)

    def test_reopen_existing_room_updates_and_moves_to_top(self):
        entry = self.state.open_room("r3", persona_count=6, now=self.now - 1)
        self.assertEqual(self.state.recent()[0].room_id, "r3")
        self.assertEqual(entry.persona_count, 6)
        self.assertEqual(len(self.state), 3)
        # open_room without a new name keeps previous name
        self.assertEqual(entry.name, "Sprint Planning")

    def test_open_room_increments_activity_and_clears_unread(self):
        self.state.touch_room("r1", unread=4, now=self.now - 100)
        self.assertEqual(self.state.recent()[0].room_id, "r1")
        self.assertEqual(self.state.recent()[0].unread, 4)
        self.state.open_room("r1", preview="Updated preview", now=self.now)
        self.assertEqual(self.state.recent()[0].unread, 0)
        self.assertEqual(self.state.recent()[0].preview, "Updated preview")

    def test_touch_room_fields(self):
        e = self.state.touch_room("r2", persona_count=4, message_count=9,
                                  preview="Newest message", unread=2, now=self.now)
        self.assertEqual((e.persona_count, e.message_count, e.unread), (4, 9, 2))
        self.assertEqual(e.preview, "Newest message")
        self.assertEqual(e.last_active_at, self.now)

    def test_rename_and_close_room(self):
        self.assertEqual(self.state.rename_room("r1", "DB Design v2").name, "DB Design v2")
        removed = self.state.close_room("r1")
        self.assertEqual(removed.room_id, "r1")
        self.assertEqual(len(self.state), 2)
        self.assertNotIn("r1", {r.room_id for r in self.state.recent()})

    def test_close_active_room_falls_back(self):
        self.state.open_room("r9", "Active", now=self.now + 10)
        self.assertEqual(self.state.active_room_id, "r9")
        self.state.close_room("r9")
        self.assertEqual(self.state.active_room_id, "r2")

    def test_max_rooms_prunes_oldest_and_clear(self):
        state = RecentRoomsState(max_rooms=3)
        for i in range(6):
            state.open_room(f"room{i}", f"Room {i}", now=self.now + i)
        self.assertEqual(len(state), 3)
        self.assertEqual([r.room_id for r in state.recent()],
                         ["room5", "room4", "room3"])
        state.clear()
        self.assertEqual(len(state), 0)
        self.assertIsNone(state.active_room_id)

    def test_limit_validation_in_recent_and_snapshot(self):
        self.assertEqual(len(self.state.recent(limit=2)), 2)
        snap = self.state.snapshot(limit=1, now=self.now)
        self.assertEqual(len(snap["rooms"]), 1)
        self.assertEqual(snap["rooms"][0]["relative_time"], "5m ago")
        with self.assertRaises(RecentRoomsError):
            self.state.recent(limit=0)
        with self.assertRaises(RecentRoomsError):
            RecentRoomsState(max_rooms=0)

    def test_relative_time_and_snapshot_fields(self):
        snap = self.state.snapshot(now=self.now)
        times = {r["room_id"]: r["relative_time"] for r in snap["rooms"]}
        self.assertEqual(times["r2"], "5m ago")
        self.assertEqual(times["r1"], "2h ago")
        self.assertEqual(times["r3"], "1d ago")
        r2 = next(r for r in snap["rooms"] if r["room_id"] == "r2")
        r3 = next(r for r in snap["rooms"] if r["room_id"] == "r3")
        self.assertTrue(r3["active"])  # last-opened room is the active room
        self.assertFalse(r2["active"])
        self.assertEqual(r2["persona_count"], 2)
        self.assertEqual(r2["preview"], "Let's check contrast")
        json.dumps(snap)  # JSON-serialisable

    def test_apply_all_event_types(self):
        # opened
        p = self.state.apply_event({
            "type": "room.opened", "room_id": "rX", "name": "New Room",
            "persona_count": 1, "preview": "hi", "color": "#EF6F6C",
        })
        self.assertEqual(p["type"], "opened")
        self.assertEqual(self.state.active_room_id, "rX")
        # touched
        p = self.state.apply_event({"type": "room.touched", "room_id": "rX",
                                    "message_count": 3, "unread": 2})
        self.assertEqual(p, {"type": "touched", "room_id": "rX"})
        # renamed
        p = self.state.apply_event({"type": "room.renamed", "room_id": "rX", "name": "Renamed"})
        self.assertEqual(p, {"type": "renamed", "room_id": "rX", "name": "Renamed"})
        # resume
        p = self.state.apply_event({"type": "resume", "room_id": "r1", "now": self.now + 5})
        self.assertEqual(p["type"], "resumed")
        self.assertEqual(self.state.active_room_id, "r1")
        self.assertEqual(self.state.recent()[0].room_id, "r1")
        # closed
        p = self.state.apply_event({"type": "room.closed", "room_id": "rX"})
        self.assertEqual(p["type"], "closed")
        self.assertNotIn("rX", {r.room_id for r in self.state.recent()})

    def test_event_validation_errors(self):
        for bad in (
            lambda: self.state.apply_event({"type": "nope"}),
            lambda: self.state.apply_event("not a mapping"),
            lambda: self.state.open_room("", "x"),
            lambda: self.state.open_room("r1", persona_count=-1),
            lambda: self.state.touch_room("ghost", unread=1),
            lambda: self.state.touch_room("r1", persona_count=-2),
            lambda: self.state.touch_room("r1", message_count=-2),
            lambda: self.state.touch_room("r1", unread=-1),
            lambda: self.state.rename_room("r1", "   "),
            lambda: self.state.rename_room("ghost", "Name"),
            lambda: self.state.close_room("ghost"),
            lambda: self.state.apply_event({"type": "resume", "room_id": "ghost"}),
        ):
            with self.assertRaises(RecentRoomsError):
                bad()

    def test_render_html_structure_and_accessibility(self):
        html = render_recent_rooms(self.state, now=self.now)
        self.assertIn('role="navigation"', html)
        self.assertIn('aria-label="Recent rooms"', html)
        self.assertEqual(html.count('class="rr-room'), 3)
        self.assertEqual(html.count('aria-current="true"'), 1)
        self.assertIn('data-room-id="r2"', html)
        self.assertIn('data-active-room="r3"', html)
        self.assertIn('data-room-count="3"', html)
        self.assertIn("rr-avatar", html)
        self.assertIn("rr-resume", html)
        self.assertIn("rr-preview", html)
        self.assertIn(">3p</span>", html)
        self.assertIn("5m ago", html)
        self.assertIn("Should we use WAL?", html)
        self.assertIn('type="button"', html)

    def test_render_unread_limited_and_empty_state(self):
        self.state.touch_room("r2", unread=3)
        html = render_recent_rooms(self.state, now=self.now)
        self.assertIn("rr-unread", html)
        self.assertIn(">3</span>", html)
        limited = render_recent_rooms(self.state, limit=1, now=self.now)
        self.assertEqual(limited.count('class="rr-room'), 1)
        empty_html = render_recent_rooms(RecentRoomsState(), now=self.now)
        self.assertEqual(empty_html.count("rr-empty"), 1)
        self.assertIn("No open rooms yet", empty_html)
        self.assertIn('data-room-count="0"', empty_html)

    def test_render_escaping_of_hostile_strings(self):
        s = RecentRoomsState()
        s.open_room('bad"><script>alert(1)</script>', '<b>Evil</b>',
                    preview='<img src=x onerror=alert(2)>', now=self.now)
        html = render_recent_rooms(s, now=self.now)
        self.assertNotIn("<script>", html)
        self.assertNotIn("<img", html)
        self.assertIn("&lt;b&gt;Evil&lt;/b&gt;", html)
        self.assertIn("&lt;img src=x onerror=alert(2)&gt;", html)
        self.assertIn("&quot;&gt;&lt;script&gt;", html)

    def test_bundle_css_and_js(self):
        bundle = render_component(self.state, now=self.now)
        self.assertTrue(bundle.startswith("<style>"))
        self.assertIn("<script>", bundle)
        self.assertIn("ApexRecentRooms", bundle)
        self.assertIn("apex:room-resume", bundle)
        no_js = render_component(self.state, now=self.now, include_js=False)
        self.assertNotIn("<script>", no_js)
        self.assertIn('role="navigation"', no_js)
        css = render_css()
        for token in (".rr-panel", ".rr-room", ".rr-active", ".rr-unread", ".rr-empty"):
            self.assertIn(token, css)
        js = render_js()
        for token in ("apex:room-resume", "data-room-id", "apex:rooms-updated",
                      "ApexRecentRooms"):
            self.assertIn(token, js)

    def test_to_json_snapshot(self):
        data = json.loads(self.state.to_json())
        self.assertEqual(data["active_room_id"], self.state.active_room_id)
        self.assertEqual(len(data["rooms"]), 3)
        self.assertEqual([r["room_id"] for r in data["rooms"]], ["r2", "r1", "r3"])


def main():
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(RecentRoomsUITests)
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    if result.wasSuccessful():
        print(TOKEN)
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
