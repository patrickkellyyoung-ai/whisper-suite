"""Batch slot states, admission limits, and a fairness preemption policy."""

from __future__ import annotations

WAITING = "WAITING"
ACTIVE = "ACTIVE"
PREEMPTED = "PREEMPTED"


class ContractError(Exception):
    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code
        self.message = message


class Slot:
    def __init__(self, seq_id: str, tokens: int, priority: int):
        self.seq_id = seq_id
        self.tokens = tokens
        self.priority = priority
        self.state = WAITING
        self.arrived = 0
        self.admitted_at = None


class BatchContract:
    """Admit sequences until size or token caps bind. Higher priority preempts lower."""

    def __init__(self, max_batch_size: int, max_batch_tokens: int):
        if max_batch_size < 1 or max_batch_tokens < 1:
            raise ContractError("malformed", "caps must be positive")
        self.max_batch_size = max_batch_size
        self.max_batch_tokens = max_batch_tokens
        self._slots: dict[str, Slot] = {}
        self._tick = 0

    def slots(self) -> list[Slot]:
        return list(self._slots.values())

    def active_tokens(self) -> int:
        return sum(s.tokens for s in self._slots.values() if s.state == ACTIVE)

    def active_count(self) -> int:
        return sum(1 for s in self._slots.values() if s.state == ACTIVE)

    def submit(self, seq_id: str, tokens: int, priority: int = 0) -> Slot:
        if not seq_id or seq_id in self._slots:
            raise ContractError("malformed", f"bad or duplicate seq_id {seq_id!r}")
        if isinstance(tokens, bool) or not isinstance(tokens, int) or tokens < 1:
            raise ContractError("malformed", "tokens must be a positive int")
        if tokens > self.max_batch_tokens:
            raise ContractError("too_large", f"{tokens} exceeds max_batch_tokens")
        if isinstance(priority, bool) or not isinstance(priority, int):
            raise ContractError("malformed", "priority must be an int")
        self._tick += 1
        slot = Slot(seq_id, tokens, priority)
        slot.arrived = self._tick
        self._slots[seq_id] = slot
        self._schedule()
        return slot

    def _schedule(self) -> None:
        # Waiting sequences, highest priority first, then earliest arrival.
        waiting = [s for s in self._slots.values() if s.state == WAITING]
        waiting.sort(key=lambda s: (-s.priority, s.arrived))
        for slot in waiting:
            self._try_admit(slot)

    def _try_admit(self, slot: Slot) -> None:
        if self._fits(slot.tokens):
            self._activate(slot)
            return
        # Preempt the lowest-priority active slot that is strictly below this one
        # and whose tokens free enough room. Ties do not preempt.
        victims = [
            s for s in self._slots.values()
            if s.state == ACTIVE and s.priority < slot.priority
        ]
        victims.sort(key=lambda s: (s.priority, -s.tokens, s.arrived))
        freed = 0
        chosen = []
        need = slot.tokens - (self.max_batch_tokens - self.active_tokens())
        size_need = 1 if self.active_count() >= self.max_batch_size else 0
        if need < 1 and size_need == 0:
            return
        for victim in victims:
            chosen.append(victim)
            freed += victim.tokens
            if freed >= max(need, 0) and (size_need == 0 or len(chosen) >= 1):
                if self.active_count() - len(chosen) + 1 <= self.max_batch_size and (
                    self.active_tokens() - freed + slot.tokens <= self.max_batch_tokens
                ):
                    for item in chosen:
                        item.state = PREEMPTED
                    self._activate(slot)
                    return
        # Not enough lower-priority work to free. Leave it waiting.

    def _fits(self, tokens: int) -> bool:
        return (
            self.active_count() + 1 <= self.max_batch_size
            and self.active_tokens() + tokens <= self.max_batch_tokens
        )

    def _activate(self, slot: Slot) -> None:
        self._tick += 1
        slot.state = ACTIVE
        slot.admitted_at = self._tick


def main() -> None:
    contract = BatchContract(max_batch_size=2, max_batch_tokens=100)
    a = contract.submit("a", 40, priority=0)
    b = contract.submit("b", 40, priority=0)
    c = contract.submit("c", 40, priority=0)
    if a.state != ACTIVE or b.state != ACTIVE or c.state != WAITING:
        raise SystemExit(f"cap failed {[s.state for s in (a, b, c)]}")
    # Same priority must not kick an active slot.
    if contract.active_count() != 2:
        raise SystemExit("same-priority preemption")
    # Higher priority takes a slot from the earliest lowest-priority active.
    d = contract.submit("d", 40, priority=2)
    if d.state != ACTIVE:
        raise SystemExit("priority was not admitted")
    preempted = [s.seq_id for s in contract.slots() if s.state == PREEMPTED]
    if preempted != ["a"]:
        raise SystemExit(f"preempted {preempted}")
    if contract.active_tokens() > contract.max_batch_tokens:
        raise SystemExit("token cap broken")
    try:
        contract.submit("huge", 101, priority=9)
        raise SystemExit("oversized request was accepted")
    except ContractError as exc:
        if exc.code != "too_large":
            raise
    print(
        f"active={contract.active_count()} tokens={contract.active_tokens()} "
        f"preempted={preempted[0]} waiting=c"
    )
    print("ATLAS-227_OK")
    print("PASS")


if __name__ == "__main__":
    main()
