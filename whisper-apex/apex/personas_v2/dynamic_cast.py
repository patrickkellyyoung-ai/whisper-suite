"""Mid-conversation cast changes for Whisper APEX v2.0 Studio.

Adding or removing a persona while a conversation is running must never
reset anyone's memory. This module wraps a CastRoom (seating, turn order) and a
PersonaMemoryStore (isolated per-persona memory) and enforces that:

- add_mid_conversation seats a persona and leaves every existing memory row untouched.
- remove_mid_conversation unseats a persona. Its memory is kept by default
  (so re-seating the same persona_id resumes it). Other personas are never touched.
- Every membership change is recorded with the turn index it happened at.
"""

from __future__ import annotations

import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

from .cast_room import CastPersona, CastRoom, CastRoomError
from .memory_store import PersonaMemoryStore


class DynamicCastError(CastRoomError):
    pass


@dataclass
class MembershipChange:
    turn: int
    action: str            # "add" | "remove" | "purge"
    persona_id: str
    memory_kept: bool
    detail: Dict[str, Any] = field(default_factory=dict)


class DynamicCast:
    def __init__(self, room: CastRoom, store: PersonaMemoryStore) -> None:
        self.room = room
        self.store = store
        self.turn = 0
        self.changes: List[MembershipChange] = []

    # ---- conversation clock -------------------------------------------
    def advance_turn(self) -> int:
        self.turn += 1
        return self.turn

    # ---- memory snapshot helpers --------------------------------------
    def _memory_snapshot(self, persona_id: str) -> List[Dict[str, Any]]:
        return self.store.query_memories(persona_id, limit=10_000)

    def memory_count(self, persona_id: str) -> int:
        return len(self._memory_snapshot(persona_id))

    # ---- membership -----------------------------------------------------
    def add_mid_conversation(self, display_name: str, role: str = "custom", **kwargs: Any) -> CastPersona:
        member = self.room.add_persona(display_name, role=role, **kwargs)
        self.changes.append(MembershipChange(
            turn=self.turn, action="add", persona_id=member.persona_id,
            memory_kept=self.memory_count(member.persona_id) > 0,
            detail={"role": member.role, "resumed_memory": self.memory_count(member.persona_id)},
        ))
        return member

    def remove_mid_conversation(self, persona_id: str, *, keep_memory: bool = True) -> CastPersona:
        member = self.room.remove_persona(persona_id)
        if keep_memory:
            self.changes.append(MembershipChange(
                turn=self.turn, action="remove", persona_id=persona_id,
                memory_kept=True,
                detail={"retained_memories": self.memory_count(persona_id)},
            ))
        else:
            deleted = self.store.delete_persona_memories(persona_id)
            self.changes.append(MembershipChange(
                turn=self.turn, action="purge", persona_id=persona_id,
                memory_kept=False, detail={"deleted_memories": deleted},
            ))
        return member

    def history(self) -> List[Dict[str, Any]]:
        return [
            {"turn": c.turn, "action": c.action, "persona_id": c.persona_id,
             "memory_kept": c.memory_kept, **c.detail}
            for c in self.changes
        ]


def main() -> int:
    with tempfile.TemporaryDirectory() as tmp:
        store = PersonaMemoryStore(Path(tmp) / "memory.db")
        dc = DynamicCast(CastRoom(name="demo", room_id="demo"), store)

        ada = dc.add_mid_conversation("Ada", role="coder")
        rex = dc.add_mid_conversation("Rex", role="reviewer")
        store.add_memory(ada.persona_id, "Ada: refactored parser")
        store.add_memory(rex.persona_id, "Rex: flagged race in cache")

        dc.advance_turn()
        tess = dc.add_mid_conversation("Tess", role="qa")
        assert dc.memory_count(ada.persona_id) == 1, "adding a persona must not reset Ada"
        assert dc.memory_count(rex.persona_id) == 1, "adding a persona must not reset Rex"

        dc.advance_turn()
        dc.remove_mid_conversation(rex.persona_id)
        assert dc.memory_count(rex.persona_id) == 1, "removal keeps memory by default"
        assert not dc.room.has_persona(rex.persona_id)
        assert dc.memory_count(ada.persona_id) == 1

        dc.advance_turn()
        rex2 = dc.add_mid_conversation("Rex", role="reviewer", persona_id="rex")
        assert dc.memory_count(rex2.persona_id) == 1, "re-seating resumes retained memory"

        dc.remove_mid_conversation(tess.persona_id, keep_memory=False)
        assert dc.memory_count(tess.persona_id) == 0, "purge deletes that persona's memory only"
        assert dc.memory_count(ada.persona_id) == 1
        print("DYNAMIC_CAST_PASS", len(dc.history()), "membership changes recorded")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
