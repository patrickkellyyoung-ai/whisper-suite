"""APEX2-016 acceptance: add/remove personas mid-conversation without resetting memory."""
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from apex.personas_v2.cast_room import CastRoom, CastRoomError
from apex.personas_v2.dynamic_cast import DynamicCast, DynamicCastError
from apex.personas_v2.memory_store import PersonaMemoryStore


class DynamicCastTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.store = PersonaMemoryStore(Path(self._tmp.name) / "memory.db")
        self.dc = DynamicCast(CastRoom(name="t", room_id="t"), self.store)

    def tearDown(self):
        self._tmp.cleanup()

    def test_adding_persona_mid_conversation_keeps_existing_memory(self):
        ada = self.dc.add_mid_conversation("Ada", role="coder")
        self.store.add_memory(ada.persona_id, "Ada: refactored parser")
        self.dc.advance_turn()
        self.dc.add_mid_conversation("Tess", role="qa")
        self.assertEqual(self.dc.memory_count(ada.persona_id), 1)
        self.assertEqual(self.dc.room.count(), 2)

    def test_removal_keeps_memory_and_other_personas_untouched(self):
        ada = self.dc.add_mid_conversation("Ada", role="coder")
        rex = self.dc.add_mid_conversation("Rex", role="reviewer")
        self.store.add_memory(ada.persona_id, "a1")
        self.store.add_memory(ada.persona_id, "a2")
        self.store.add_memory(rex.persona_id, "r1")
        self.dc.remove_mid_conversation(rex.persona_id)
        self.assertFalse(self.dc.room.has_persona(rex.persona_id))
        self.assertEqual(self.dc.memory_count(rex.persona_id), 1)
        self.assertEqual(self.dc.memory_count(ada.persona_id), 2)
        self.assertTrue(self.dc.room.has_persona(ada.persona_id))

    def test_reseating_same_persona_id_resumes_memory(self):
        rex = self.dc.add_mid_conversation("Rex", role="reviewer", persona_id="rex")
        self.store.add_memory(rex.persona_id, "flagged cache race")
        self.dc.remove_mid_conversation("rex")
        back = self.dc.add_mid_conversation("Rex", role="reviewer", persona_id="rex")
        self.assertEqual(self.dc.memory_count(back.persona_id), 1)
        self.assertEqual(self.store.query_memories("rex", limit=5)[0]["content"], "flagged cache race")

    def test_purge_deletes_only_that_persona(self):
        ada = self.dc.add_mid_conversation("Ada", role="coder")
        tess = self.dc.add_mid_conversation("Tess", role="qa")
        self.store.add_memory(ada.persona_id, "keep me")
        self.store.add_memory(tess.persona_id, "delete me")
        self.dc.remove_mid_conversation(tess.persona_id, keep_memory=False)
        self.assertEqual(self.dc.memory_count(tess.persona_id), 0)
        self.assertEqual(self.dc.memory_count(ada.persona_id), 1)

    def test_turn_index_and_history_recorded(self):
        ada = self.dc.add_mid_conversation("Ada", role="coder")
        self.dc.advance_turn()
        self.dc.advance_turn()
        self.dc.remove_mid_conversation(ada.persona_id)
        hist = self.dc.history()
        self.assertEqual([h["action"] for h in hist], ["add", "remove"])
        self.assertEqual(hist[1]["turn"], 2)
        self.assertTrue(hist[1]["memory_kept"])

    def test_invalid_operations_raise_and_do_not_log(self):
        with self.assertRaises(CastRoomError):
            self.dc.add_mid_conversation("X", role="nonexistent")
        with self.assertRaises(CastRoomError):
            self.dc.remove_mid_conversation("ghost")
        self.assertEqual(self.dc.history(), [])

    def test_duplicate_seat_rejected(self):
        self.dc.add_mid_conversation("Ada", role="coder", persona_id="ada")
        with self.assertRaises(CastRoomError):
            self.dc.add_mid_conversation("Ada2", role="coder", persona_id="ada")
        self.assertEqual(len(self.dc.history()), 1)


if __name__ == "__main__":
    unittest.main()
