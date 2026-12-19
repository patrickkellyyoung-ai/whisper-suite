"""ATLAS3-124 acceptance tests for persona-affine KV slot management."""
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from atlas.native.perf.persona_kv_slots import PersonaKVError, PersonaKVSlotManager


class PersonaKVSlotManagerTests(unittest.TestCase):
    def test_geometry_byte_formula_and_real_prefix_reuse(self):
        manager = PersonaKVSlotManager(2, 64, n_layers=4, n_kv_heads=8,
                                       head_dim=16, dtype_bytes=2)
        self.assertEqual(manager.bytes_per_token, 2 * 4 * 8 * 16 * 2)
        first = manager.acquire("realm:a", "npc:captain", "prompt-v7", 12, 20)
        self.assertIsNotNone(first)
        self.assertFalse(first.cache_hit)
        self.assertEqual(manager.active_bytes(), 20 * 2048)
        manager.release("realm:a")
        second = manager.acquire("realm:b", "npc:captain", "prompt-v7", 12, 14)
        self.assertTrue(second.cache_hit)
        self.assertEqual(second.slot, first.slot)
        self.assertEqual(second.prefix_tokens, 12)
        self.assertEqual(manager.stats()["hits"], 1)

    def test_revision_change_invalidates_prefix_and_lru_evicts_idle_slot(self):
        clock = [0.0]
        manager = PersonaKVSlotManager(1, 16, 10, clock=lambda: clock[0])
        old = manager.acquire("s1", "npc:healer", "r1", 4, 6)
        manager.release("s1")
        clock[0] += 1
        new = manager.acquire("s2", "npc:healer", "r2", 5, 5)
        self.assertFalse(new.cache_hit)
        self.assertEqual(manager.persona_for(new.slot), ("npc:healer", "r2"))
        self.assertEqual(manager.stats()["evictions"], 1)
        self.assertEqual(old.slot, new.slot)

    def test_fifo_waiter_gets_released_slot_and_cache_hit(self):
        manager = PersonaKVSlotManager(1, 32, 8)
        active = manager.acquire("active", "npc:smith", "r1", 7, 11)
        self.assertIsNone(manager.acquire("queued-1", "npc:smith", "r1", 7, 9))
        self.assertIsNone(manager.acquire("queued-2", "npc:oracle", "r2", 5, 6))
        self.assertEqual(manager.waiting(), ("queued-1", "queued-2"))
        promoted = manager.release("active")
        self.assertEqual(promoted.session_id, "queued-1")
        self.assertTrue(promoted.cache_hit)
        self.assertEqual(promoted.slot, active.slot)
        self.assertEqual(manager.waiting(), ("queued-2",))
        self.assertEqual(manager.stats()["promotions"], 1)
        self.assertEqual(manager.release("queued-1").session_id, "queued-2")

    def test_growth_overflow_is_atomic_and_release_retains_only_prefix(self):
        manager = PersonaKVSlotManager(1, 10, 16)
        manager.acquire("x", "npc:mage", "r3", 3, 8)
        with self.assertRaises(PersonaKVError):
            manager.append_tokens("x", 3)
        self.assertEqual(manager.tokens_used("x"), 8)
        self.assertEqual(manager.append_tokens("x", 2), 10)
        manager.release("x")
        self.assertEqual(manager.active_bytes(), 0)
        self.assertEqual(manager.used_bytes(), 3 * 16)
        self.assertEqual(manager.capacity_bytes(), 10 * 16)

    def test_invalid_identity_geometry_and_transition_rejected(self):
        for args in ((0, 4, 1), (1, 0, 1), (1, 4, None)):
            with self.subTest(args=args), self.assertRaises(PersonaKVError):
                PersonaKVSlotManager(*args)
        manager = PersonaKVSlotManager(1, 8, 2)
        with self.assertRaises(PersonaKVError):
            manager.acquire("s", "npc", "r", 5, 4)
        manager.acquire("s", "npc", "r", 2, 2)
        with self.assertRaises(PersonaKVError):
            manager.acquire("s", "npc", "r", 2, 2)
        with self.assertRaises(PersonaKVError):
            manager.release("missing")
        with self.assertRaises(PersonaKVError):
            manager.persona_for(1)
        self.assertTrue(manager.cancel_waiting("absent") is False)


if __name__ == "__main__":
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(PersonaKVSlotManagerTests)
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    if not result.wasSuccessful():
        raise SystemExit(1)
    print("ATLAS3_124_R2_TESTS_OK: 5 lifecycle, cache, accounting, and validation cases")
