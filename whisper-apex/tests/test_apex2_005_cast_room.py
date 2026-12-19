"""APEX2-005 acceptance: unlimited cast room manager."""
import json
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from apex.personas_v2.cast_room import (
    CastPersona, CastRoom, CastRoomError, DEFAULT_ROLES, SCHEMA_VERSION, TOKEN,
)
from apex.personas_v2.speaker_selector import SpeakerSelector


class CastRoomTests(unittest.TestCase):
    def test_builtin_roles_available(self):
        room = CastRoom(name="T")
        roles = {r["role"]: r for r in room.list_roles()}
        for role in ("coder", "reviewer", "qa", "researcher", "custom"):
            self.assertIn(role, roles)
            self.assertTrue(roles[role]["builtin"])
        self.assertEqual(DEFAULT_ROLES["coder"].label, "Coder")
        self.assertIn("implementation", DEFAULT_ROLES["coder"].default_topics)
        self.assertIn("coverage", DEFAULT_ROLES["qa"].default_topics)

    def test_unlimited_cast_and_unique_ids(self):
        room = CastRoom(name="Big Room")
        self.assertIsNone(room.max_cast)
        self.assertFalse(room.is_full())
        pids = {room.add_persona(f"Persona {i}", role="coder").persona_id for i in range(60)}
        self.assertEqual(room.count(), 60)
        self.assertEqual(len(pids), 60)
        # duplicate display names generate unique suffixed ids
        first = room.add_persona("Ada", role="coder")
        second = room.add_persona("Ada", role="coder")
        third = room.add_persona("Ada", role="coder")
        self.assertEqual((first.persona_id, second.persona_id, third.persona_id),
                         ("ada", "ada_2", "ada_3"))

    def test_max_cast_enforced_when_set(self):
        room = CastRoom(max_cast=2)
        room.add_persona("A", role="qa")
        room.add_persona("B", role="qa")
        self.assertTrue(room.is_full())
        with self.assertRaises(CastRoomError):
            room.add_persona("C", role="qa")
        room.remove_persona("b")
        self.assertFalse(room.is_full())
        self.assertEqual(room.add_persona("C", role="coder").persona_id, "c")
        with self.assertRaises(CastRoomError):
            CastRoom(max_cast=0)

    def test_role_defaults_inherited_and_overridable(self):
        room = CastRoom()
        researcher = room.add_persona("Nova", role="researcher")
        self.assertEqual(researcher.role, "researcher")
        self.assertIn("research", researcher.topics)
        self.assertTrue(researcher.system_prompt.startswith("You are the Researcher"))
        self.assertEqual(researcher.priority_weight, 1.0)

        custom = room.add_persona(
            "Kai", role="coder", topics=["Realtime", "audio"],
            priority_weight=2.5, system_prompt="Ship audio.", model="qwen-4b",
            metadata={"voice": "alloy"},
        )
        self.assertEqual(custom.topics, ("realtime", "audio"))
        self.assertEqual(custom.priority_weight, 2.5)
        self.assertEqual(custom.system_prompt, "Ship audio.")
        self.assertEqual(custom.model, "qwen-4b")
        self.assertEqual(custom.metadata, {"voice": "alloy"})

    def test_custom_role_registration(self):
        room = CastRoom()
        tpl = room.register_role(
            "Security Auditor", label="Sec", default_topics=("Auth", "Encryption "),
            system_prompt="Audit.", priority_weight=1.4,
        )
        self.assertEqual(tpl.role, "security_auditor")
        self.assertEqual(tpl.default_topics, ("auth", "encryption"))
        member = room.add_persona("Mira", role="Security Auditor")
        self.assertEqual(member.role, "security_auditor")
        self.assertEqual(member.topics, ("auth", "encryption"))
        self.assertEqual(member.priority_weight, 1.4)
        with self.assertRaises(CastRoomError):
            room.add_persona("Ghost", role="not_a_role")

    def test_mid_conversation_add_remove_preserves_existing_cast(self):
        room = CastRoom(name="Live Room")
        ada = room.add_persona("Ada", role="coder")
        rex = room.add_persona("Rex", role="reviewer")
        room.add_persona("Tess", role="qa")
        room.set_turn_order(["ada", "rex", "tess"])
        # add mid-conversation
        nova = room.add_persona("Nova", role="researcher")
        self.assertEqual(room.count(), 4)
        self.assertEqual(room.get_persona("ada"), ada)
        self.assertEqual(room.get_persona("rex"), rex)
        self.assertEqual(room.get_persona(nova.persona_id).display_name, "Nova")
        self.assertEqual(room.turn_order, ["ada", "rex", "tess", "nova"])
        # remove mid-conversation
        room.remove_persona("rex")
        self.assertFalse(room.has_persona("rex"))
        self.assertEqual(room.turn_order, ["ada", "tess", "nova"])
        self.assertEqual(room.get_persona("ada").display_name, "Ada")

    def test_update_persona_and_set_role(self):
        room = CastRoom()
        member = room.add_persona("Ada", role="coder")
        updated = room.update_persona(
            "ada", display_name="Ada Lovelace", topics=["math", "algorithms"],
            priority_weight=1.6, model="qwen-9b", metadata={"k": 1},
        )
        self.assertEqual(updated.display_name, "Ada Lovelace")
        self.assertEqual(updated.topics, ("math", "algorithms"))
        self.assertEqual(updated.priority_weight, 1.6)
        self.assertEqual(updated.model, "qwen-9b")

        bare = room.add_persona("Blank", role="custom")
        self.assertEqual(bare.topics, ())
        room.set_role("blank", "qa")
        self.assertEqual(room.get_persona("blank").role, "qa")
        self.assertIn("testing", room.get_persona("blank").topics)

        with self.assertRaises(CastRoomError):
            room.update_persona("ada", nonexistent_field=1)
        with self.assertRaises(CastRoomError):
            room.update_persona("ada", priority_weight=-1)
        with self.assertRaises(CastRoomError):
            room.update_persona("ada", display_name="  ")
        with self.assertRaises(CastRoomError):
            room.update_persona("ghost", model="x")
        with self.assertRaises(CastRoomError):
            room.set_role("ada", "nope")

    def test_queries_grouping_and_selector_profiles(self):
        room = CastRoom()
        room.add_persona("Ada", role="coder", topics=["python", "api"])
        room.add_persona("Rex", role="reviewer", topics=["api", "design"])
        room.add_persona("Tess", role="qa")
        room.add_persona("Cora", role="coder")
        self.assertEqual(room.count(), 4)
        self.assertEqual(len(room.list_personas()), 4)
        coders = room.list_personas(role="coder")
        self.assertEqual({c.persona_id for c in coders}, {"ada", "cora"})
        self.assertEqual(room.by_role(), {"coder": ["ada", "cora"], "reviewer": ["rex"], "qa": ["tess"]})

        profiles = room.selector_profiles()
        self.assertEqual(len(profiles), 4)
        selector = SpeakerSelector()
        picked = selector.select_speakers("who should own the python api?", profiles)
        self.assertEqual(picked[0]["persona_id"], "ada")

    def test_turn_order_rotation(self):
        room = CastRoom()
        for name, role in (("Ada", "coder"), ("Rex", "reviewer"), ("Tess", "qa")):
            room.add_persona(name, role=role)
        self.assertEqual(room.turn_order, ["ada", "rex", "tess"])
        self.assertEqual(room.next_speaker(), "ada")
        self.assertEqual(room.next_speaker("ada"), "rex")
        self.assertEqual(room.next_speaker("tess"), "ada")
        self.assertEqual(room.next_speaker("unknown"), "ada")
        room.set_turn_order(["tess", "ada"])
        self.assertEqual(room.turn_order, ["tess", "ada", "rex"])
        self.assertEqual(room.next_speaker("ada"), "rex")
        with self.assertRaises(CastRoomError):
            room.set_turn_order([])
        with self.assertRaises(CastRoomError):
            room.set_turn_order(["ada", "ada"])
        with self.assertRaises(CastRoomError):
            room.set_turn_order(["ada", "ghost"])

    def test_memory_namespace_isolation(self):
        room = CastRoom(room_id="studio-7")
        room.add_persona("Ada", role="coder")
        room.add_persona("Rex", role="reviewer")
        self.assertEqual(room.memory_namespace("ada"), "persona:studio-7:ada")
        self.assertNotEqual(room.memory_namespace("ada"), room.memory_namespace("rex"))
        with self.assertRaises(CastRoomError):
            room.memory_namespace("ghost")

    def test_json_roundtrip_and_schema(self):
        room = CastRoom(name="Roundtrip", room_id="rt-1")
        room.register_role("security", label="Sec", default_topics=("auth",),
                           system_prompt="Audit.", priority_weight=1.3)
        room.add_persona("Ada", role="coder", model="qwen-9b", metadata={"n": 1})
        room.add_persona("Mira", role="security")
        room.add_persona("Tess", role="qa")
        room.set_turn_order(["tess", "ada", "mira"])
        payload = json.loads(room.to_json())
        self.assertEqual(payload["schema_version"], SCHEMA_VERSION)
        clone = CastRoom.from_json(room.to_json())
        self.assertEqual(clone.room_id, "rt-1")
        self.assertEqual(clone.name, "Roundtrip")
        self.assertEqual(clone.count(), 3)
        self.assertEqual(clone.turn_order, ["tess", "ada", "mira"])
        self.assertEqual(clone.get_persona("ada").model, "qwen-9b")
        self.assertEqual(clone.get_persona("ada").metadata, {"n": 1})
        self.assertEqual(clone.get_persona("mira").topics, ("auth",))
        self.assertEqual(clone.get_persona("mira").priority_weight, 1.3)
        self.assertEqual([h["action"] for h in clone.history()],
                         [h["action"] for h in room.history()])

    def test_from_dict_validation(self):
        with self.assertRaises(CastRoomError):
            CastRoom.from_json("{not json")
        with self.assertRaises(CastRoomError):
            CastRoom.from_dict([])
        with self.assertRaises(CastRoomError):
            CastRoom.from_dict({"cast": [{"persona_id": "x"}]})
        with self.assertRaises(CastRoomError):
            CastRoom.from_dict({"cast": [
                {"persona_id": "a", "display_name": "A"},
                {"persona_id": "a", "display_name": "B"},
            ]})
        loaded = CastRoom.from_dict({"cast": [{"persona_id": "solo", "display_name": "Solo"}]})
        self.assertEqual(loaded.count(), 1)
        self.assertEqual(loaded.turn_order, ["solo"])

    def test_errors_and_history(self):
        room = CastRoom()
        initial_history = len(room.history())
        room.add_persona("Ada", role="coder")
        room.update_persona("ada", model="qwen-9b")
        room.remove_persona("ada")
        actions = [h["action"] for h in room.history()[initial_history:]]
        self.assertEqual(actions, ["add", "update", "remove"])

        for bad in (
            lambda: room.add_persona("", role="coder"),
            lambda: room.add_persona("X", role="coder", persona_id="   "),
            lambda: room.get_persona("ghost"),
            lambda: room.remove_persona("ghost"),
        ):
            with self.assertRaises(CastRoomError):
                bad()

        room.add_persona("Ada", role="coder", persona_id="fixed")
        with self.assertRaises(CastRoomError):
            room.add_persona("Other", role="coder", persona_id="fixed")
        with self.assertRaises(CastRoomError):
            room.register_role("   ")


def main():
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(CastRoomTests)
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    if result.wasSuccessful():
        print(TOKEN)
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
