import unittest
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from atlas.batch.kv_slots import KVSlotError, KVSlotManager, SlotAssignment


class KVSlotManagerTests(unittest.TestCase):
    def test_released_slot_is_immediately_reused_by_fifo_head(self):
        manager = KVSlotManager(2)
        manager.acquire("a")
        manager.acquire("b")
        self.assertIsNone(manager.acquire("c"))
        self.assertIsNone(manager.acquire("d"))
        promoted = manager.release("b")
        self.assertEqual(promoted, SlotAssignment("c", 1))
        self.assertEqual(manager.slot_for("c"), 1)
        self.assertEqual(manager.waiting(), ("d",))
        self.assertEqual(manager.release("a"), SlotAssignment("d", 0))

    def test_rejects_duplicate_ids_and_invalid_release(self):
        manager = KVSlotManager(1)
        manager.acquire("x")
        with self.assertRaises(KVSlotError):
            manager.acquire("x")
        with self.assertRaises(KVSlotError):
            manager.release("missing")

    def test_rejects_invalid_capacity_and_identifier(self):
        for capacity in (0, -1, True):
            with self.subTest(capacity=capacity), self.assertRaises(KVSlotError):
                KVSlotManager(capacity)
        with self.assertRaises(KVSlotError):
            KVSlotManager(1).acquire("  ")


class TokenGrowthAccountingTests(unittest.TestCase):
    """ATLAS-230 extension: per-sequence token growth + byte accounting."""

    def test_growth_bounds_and_byte_accounting(self):
        manager = KVSlotManager(3, max_tokens_per_slot=16, bytes_per_token=100)
        manager.acquire("a", initial_tokens=4)
        manager.acquire("b")
        self.assertEqual(manager.append_tokens("a", 12), 16)
        with self.assertRaises(KVSlotError):
            manager.append_tokens("a", 1)  # would overflow the slot
        self.assertEqual(manager.tokens_used("a"), 16)  # no partial growth
        self.assertEqual(manager.grow_to("b", 9), 9)
        with self.assertRaises(KVSlotError):
            manager.grow_to("b", 3)  # shrink rejected
        with self.assertRaises(KVSlotError):
            manager.append_tokens("ghost", 1)
        self.assertEqual(manager.used_bytes(), 25 * 100)
        self.assertEqual(manager.capacity_bytes(), 3 * 16 * 100)
        self.assertEqual(manager.slot_offset("b"), 16)
        self.assertEqual(manager.free_count(), 1)

    def test_queued_initial_tokens_survive_promotion_and_release_clears(self):
        manager = KVSlotManager(1, max_tokens_per_slot=32, bytes_per_token=4)
        manager.acquire("first", initial_tokens=10)
        self.assertIsNone(manager.acquire("queued", initial_tokens=7))
        with self.assertRaises(KVSlotError):
            manager.acquire("too-big", initial_tokens=33)
        promoted = manager.release("first")
        self.assertEqual(promoted, SlotAssignment("queued", 0))
        self.assertEqual(manager.tokens_used("queued"), 7)
        self.assertEqual(manager.used_bytes(), 28)
        manager.release("queued")
        self.assertEqual(manager.used_bytes(), 0)
        self.assertTrue(manager.is_active("queued") is False)


if __name__ == "__main__":
    _result = unittest.main(exit=False, verbosity=2)
    if not _result.result.wasSuccessful():
        raise SystemExit(1)
    print("ATLAS-230 PASS: FIFO slot reuse + token growth accounting")
    print("ATLAS230_KV_SLOTS_OK")
