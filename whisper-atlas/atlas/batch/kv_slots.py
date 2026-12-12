"""Per-sequence KV-cache slot allocation for continuous batching.

The manager owns a fixed number of reusable slot indices. Requests that do not
fit wait FIFO; releasing a sequence transfers its slot directly to the next
waiting sequence before returning.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass


class KVSlotError(ValueError):
    """Invalid sequence or slot operation."""


@dataclass(frozen=True)
class SlotAssignment:
    sequence_id: str
    slot: int


class KVSlotManager:
    """Manage a fixed pool of slots and a FIFO queue of waiting sequences."""

    def __init__(self, capacity: int, max_tokens_per_slot: int = 0,
                 bytes_per_token: int = 0) -> None:
        if isinstance(capacity, bool) or not isinstance(capacity, int) or capacity < 1:
            raise KVSlotError("capacity must be a positive integer")
        for name, value in (("max_tokens_per_slot", max_tokens_per_slot),
                            ("bytes_per_token", bytes_per_token)):
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise KVSlotError(f"{name} must be a non-negative integer")
        self.capacity = capacity
        self.max_tokens_per_slot = max_tokens_per_slot
        self.bytes_per_token = bytes_per_token
        self._owners: list[str | None] = [None] * capacity
        self._slot_by_sequence: dict[str, int] = {}
        self._waiting: deque[str] = deque()
        self._waiting_set: set[str] = set()
        # ATLAS-230 extension: per-sequence appended-token accounting.
        # max_tokens_per_slot == 0 means untracked/unbounded growth.
        self._tokens: dict[str, int] = {}
        self._pending_tokens: dict[str, int] = {}

    def _check_token_count(self, sequence_id: str, tokens: int) -> None:
        if tokens < 0:
            raise KVSlotError(f"token count for {sequence_id!r} must be >= 0, got {tokens}")
        if self.max_tokens_per_slot and tokens > self.max_tokens_per_slot:
            raise KVSlotError(
                f"sequence {sequence_id!r} token count {tokens} exceeds slot "
                f"capacity {self.max_tokens_per_slot}")

    def acquire(self, sequence_id: str, initial_tokens: int = 0) -> SlotAssignment | None:
        """Allocate immediately, or enqueue and return None while at capacity."""
        sequence_id = self._validate_id(sequence_id)
        self._check_token_count(sequence_id, initial_tokens)
        if sequence_id in self._slot_by_sequence or sequence_id in self._waiting_set:
            raise KVSlotError(f"sequence already registered: {sequence_id}")
        try:
            slot = self._owners.index(None)
        except ValueError:
            self._waiting.append(sequence_id)
            self._waiting_set.add(sequence_id)
            self._pending_tokens[sequence_id] = initial_tokens
            return None
        self._owners[slot] = sequence_id
        self._slot_by_sequence[sequence_id] = slot
        self._tokens[sequence_id] = initial_tokens
        return SlotAssignment(sequence_id, slot)

    def release(self, sequence_id: str) -> SlotAssignment | None:
        """Release an active sequence and immediately hand its slot to FIFO head.

        Returns the promoted assignment, if a request was waiting.
        """
        if sequence_id not in self._slot_by_sequence:
            raise KVSlotError(f"sequence does not own a slot: {sequence_id!r}")
        slot = self._slot_by_sequence.pop(sequence_id)
        self._owners[slot] = None
        self._tokens.pop(sequence_id, None)
        if not self._waiting:
            return None
        next_id = self._waiting.popleft()
        self._waiting_set.remove(next_id)
        self._owners[slot] = next_id
        self._slot_by_sequence[next_id] = slot
        self._tokens[next_id] = self._pending_tokens.pop(next_id, 0)
        return SlotAssignment(next_id, slot)

    # -- ATLAS-230 extension: token growth & byte accounting ----------------
    def append_tokens(self, sequence_id: str, count: int) -> int:
        """Grow an active sequence by `count` tokens; return its new total."""
        sequence_id = self._validate_id(sequence_id)
        if sequence_id not in self._slot_by_sequence:
            raise KVSlotError(f"sequence {sequence_id!r} owns no slot")
        if isinstance(count, bool) or not isinstance(count, int) or count < 0:
            raise KVSlotError(f"count must be a non-negative integer, got {count!r}")
        new_total = self._tokens.get(sequence_id, 0) + count
        self._check_token_count(sequence_id, new_total)
        self._tokens[sequence_id] = new_total
        return new_total

    def grow_to(self, sequence_id: str, total_tokens: int) -> int:
        """Set an active sequence's token total (growth only)."""
        sequence_id = self._validate_id(sequence_id)
        if sequence_id not in self._slot_by_sequence:
            raise KVSlotError(f"sequence {sequence_id!r} owns no slot")
        current = self._tokens.get(sequence_id, 0)
        if total_tokens < current:
            raise KVSlotError(
                f"grow_to cannot shrink {sequence_id!r} from {current} to {total_tokens}")
        self._check_token_count(sequence_id, total_tokens)
        self._tokens[sequence_id] = total_tokens
        return total_tokens

    def tokens_used(self, sequence_id: str) -> int:
        sequence_id = self._validate_id(sequence_id)
        if sequence_id not in self._slot_by_sequence:
            raise KVSlotError(f"sequence {sequence_id!r} owns no slot")
        return self._tokens.get(sequence_id, 0)

    def is_active(self, sequence_id: str) -> bool:
        try:
            sequence_id = self._validate_id(sequence_id)
        except KVSlotError:
            return False
        return sequence_id in self._slot_by_sequence

    def active_count(self) -> int:
        return len(self._slot_by_sequence)

    def free_count(self) -> int:
        return self.capacity - self.active_count()

    def used_bytes(self) -> int:
        return sum(self._tokens.values()) * self.bytes_per_token

    def capacity_bytes(self) -> int:
        return self.capacity * self.max_tokens_per_slot * self.bytes_per_token

    def slot_offset(self, sequence_id: str) -> int:
        """Flat-buffer token offset of this sequence's KV region."""
        if not self.max_tokens_per_slot:
            raise KVSlotError("slot_offset requires max_tokens_per_slot > 0")
        slot = self.slot_for(self._validate_id(sequence_id))
        if slot is None:
            raise KVSlotError(f"sequence {sequence_id!r} owns no slot")
        return slot * self.max_tokens_per_slot

    def slot_for(self, sequence_id: str) -> int | None:
        return self._slot_by_sequence.get(sequence_id)

    def waiting(self) -> tuple[str, ...]:
        return tuple(self._waiting)

    def active(self) -> tuple[SlotAssignment, ...]:
        return tuple(SlotAssignment(owner, i) for i, owner in enumerate(self._owners)
                     if owner is not None)

    @staticmethod
    def _validate_id(sequence_id: str) -> str:
        if not isinstance(sequence_id, str) or not sequence_id.strip():
            raise KVSlotError("sequence_id must be a non-empty string")
        return sequence_id.strip()


def main() -> None:
    manager = KVSlotManager(1)
    first = manager.acquire("first")
    queued = manager.acquire("queued")
    if first != SlotAssignment("first", 0) or queued is not None:
        raise SystemExit("initial allocation or queueing failed")
    promoted = manager.release("first")
    if promoted != SlotAssignment("queued", 0) or manager.slot_for("queued") != 0:
        raise SystemExit("released slot was not immediately reused")
    print("ATLAS-230_OK: released slot 0 immediately assigned to queued sequence")


if __name__ == "__main__":
    main()
