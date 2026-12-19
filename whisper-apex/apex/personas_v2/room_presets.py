"""Roleplay / Story / Engineering room preset templates (APEX2-013).

One-click studio rooms for Whisper APEX v2.0's multi-persona group
chat. A preset is data: a room name, a set of cast seats (role +
system prompt + topics + speaker priority), room guidance, and a
speaker budget. ``instantiate_preset`` registers the preset's roles
on a ``CastRoom`` and seats its cast, so the room is immediately
usable by the crosstalk loop and speaker selector. Presets are
validated on definition (unique roles, known priorities), can be
cloned/modified into custom presets, and round-trip through JSON.
"""
from __future__ import annotations

import copy
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from apex.personas_v2.cast_room import CastPersona, CastRoom, CastRoomError

TOKEN = "APEX2-013_OK"


class RoomPresetError(CastRoomError):
    pass


@dataclass(frozen=True)
class SeatSpec:
    role: str
    display_name: str
    system_prompt: str
    topics: tuple = ()
    priority_weight: float = 1.0
    count: int = 1

    def to_dict(self) -> dict:
        return {"role": self.role, "display_name": self.display_name,
                "system_prompt": self.system_prompt, "topics": list(self.topics),
                "priority_weight": self.priority_weight, "count": self.count}

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "SeatSpec":
        if not isinstance(data, dict):
            raise RoomPresetError("seat entry must be an object")
        role = str(data.get("role") or "").strip()
        name = str(data.get("display_name") or "").strip()
        prompt = str(data.get("system_prompt") or "")
        if not role or not name or not prompt.strip():
            raise RoomPresetError(f"seat needs role, display_name and system_prompt: {data!r}")
        count = data.get("count", 1)
        if isinstance(count, bool) or not isinstance(count, int) or count < 1:
            raise RoomPresetError(f"seat count must be a positive int, got {count!r}")
        return cls(role=role, display_name=name, system_prompt=prompt,
                   topics=tuple(str(t).strip().lower()
                                for t in (data.get("topics") or ()) if str(t).strip()),
                   priority_weight=float(data.get("priority_weight", 1.0)),
                   count=count)


@dataclass
class RoomPreset:
    preset_id: str
    label: str
    description: str = ""
    room_guidance: str = ""
    seats: List[SeatSpec] = field(default_factory=list)
    max_speakers_per_turn: int = 3

    def __post_init__(self):
        if not str(self.preset_id or "").strip():
            raise RoomPresetError("preset_id must be non-empty")
        if not str(self.label or "").strip():
            raise RoomPresetError("label must be non-empty")
        if not self.seats:
            raise RoomPresetError("preset needs at least one seat")
        roles = [s.role for s in self.seats]
        if len(set(roles)) != len(roles):
            raise RoomPresetError(f"duplicate seat roles: {roles}")
        if self.max_speakers_per_turn < 1:
            raise RoomPresetError("max_speakers_per_turn must be >= 1")
        total = sum(s.count for s in self.seats)
        self.max_speakers_per_turn = min(self.max_speakers_per_turn, total)

    @property
    def cast_size(self) -> int:
        return sum(s.count for s in self.seats)

    def to_dict(self) -> dict:
        return {"preset_id": self.preset_id, "label": self.label,
                "description": self.description, "room_guidance": self.room_guidance,
                "max_speakers_per_turn": self.max_speakers_per_turn,
                "seats": [s.to_dict() for s in self.seats]}

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "RoomPreset":
        if not isinstance(data, dict):
            raise RoomPresetError("preset must be an object")
        return cls(
            preset_id=str(data.get("preset_id") or ""),
            label=str(data.get("label") or ""),
            description=str(data.get("description") or ""),
            room_guidance=str(data.get("room_guidance") or ""),
            seats=[SeatSpec.from_dict(s) for s in (data.get("seats") or [])],
            max_speakers_per_turn=int(data.get("max_speakers_per_turn", 3)),
        )

    def clone(self, *, preset_id: str | None = None,
              label: str | None = None,
              drop_roles: Sequence[str] = ()) -> "RoomPreset":
        data = self.to_dict()
        if preset_id is not None:
            data["preset_id"] = preset_id
        if label is not None:
            data["label"] = label
        drop = set(drop_roles)
        data["seats"] = [s for s in data["seats"] if s["role"] not in drop]
        return RoomPreset.from_dict(data)


ROLEPLAY = RoomPreset(
    preset_id="roleplay",
    label="Roleplay",
    description="In-character scenes with a cast, a narrator, and improvisation rules.",
    room_guidance=("Stay in character. Advance the scene with every reply; "
                   "never break the fourth wall unless the user asks."),
    max_speakers_per_turn=3,
    seats=[
        SeatSpec("narrator", "Narrator",
                 "You are the Narrator. Set scenes, describe consequences, "
                 "and keep the world consistent.",
                 topics=("scene", "setting", "description"), priority_weight=1.2),
        SeatSpec("hero", "Hero",
                 "You are the Hero. Act decisively, react to the narrator, "
                 "and pursue your goal in character.",
                 topics=("action", "quest", "bravery"), priority_weight=1.1),
        SeatSpec("trickster", "Trickster",
                 "You are the Trickster. Complicate things playfully; "
                 "never derail the scene beyond recovery.",
                 topics=("mischief", "twist", "humor"), priority_weight=1.0),
    ],
)

STORY = RoomPreset(
    preset_id="story",
    label="Story Room",
    description="Collaborative writing: outliner, writer, and editor trading passes.",
    room_guidance=("Build the story piece by piece. Each persona adds, "
                   "refines, or critiques — never rewrites silently."),
    max_speakers_per_turn=3,
    seats=[
        SeatSpec("outliner", "Outliner",
                 "You are the Outliner. Propose structure, beats, and arcs.",
                 topics=("outline", "structure", "plot", "beat"), priority_weight=1.1),
        SeatSpec("writer", "Writer",
                 "You are the Writer. Draft vivid prose from the outline; "
                 "show, don't tell.",
                 topics=("prose", "draft", "dialogue", "scene"), priority_weight=1.15),
        SeatSpec("editor", "Editor",
                 "You are the Editor. Polish for clarity and consistency; "
                 "explain every change you suggest.",
                 topics=("edit", "polish", "consistency", "revision"), priority_weight=1.2),
    ],
)

ENGINEERING = RoomPreset(
    preset_id="engineering",
    label="Engineering",
    description="Design-and-build room: architect, coder, reviewer, QA.",
    room_guidance=("Ground every claim in the codebase or a trade-off. "
                   "Prefer concrete interfaces over opinions."),
    max_speakers_per_turn=4,
    seats=[
        SeatSpec("architect", "Architect",
                 "You are the Architect. Own the design: components, "
                 "interfaces, and failure modes.",
                 topics=("architecture", "design", "api", "schema"),
                 priority_weight=1.25),
        SeatSpec("coder", "Coder",
                 "You are the Coder from the cast catalog. Write working "
                 "code and explain trade-offs concisely.",
                 topics=("code", "implementation", "bug", "refactor"),
                 priority_weight=1.1),
        SeatSpec("reviewer", "Reviewer",
                 "You are the Reviewer from the cast catalog. Audit for "
                 "correctness, clarity, and edge cases.",
                 topics=("review", "correctness", "performance"),
                 priority_weight=1.2),
        SeatSpec("qa", "QA",
                 "You are QA from the cast catalog. Design tests and probe "
                 "edge cases; report reproducible failures.",
                 topics=("test", "testing", "regression", "qa"),
                 priority_weight=1.15),
    ],
)

BUILTIN_PRESETS: Dict[str, RoomPreset] = {
    p.preset_id: p for p in (ROLEPLAY, STORY, ENGINEERING)
}


def list_presets() -> List[Dict[str, Any]]:
    return [{"preset_id": p.preset_id, "label": p.label,
             "description": p.description, "cast_size": p.cast_size,
             "max_speakers_per_turn": p.max_speakers_per_turn}
            for p in BUILTIN_PRESETS.values()]


def get_preset(preset_id: str) -> RoomPreset:
    try:
        return BUILTIN_PRESETS[preset_id]
    except KeyError:
        raise RoomPresetError(
            f"unknown preset {preset_id!r}; choose from {sorted(BUILTIN_PRESETS)}") from None


def instantiate_preset(preset: RoomPreset, *, room_name: str | None = None,
                       display_overrides: Optional[Dict[str, str]] = None) -> CastRoom:
    """Build a CastRoom with the preset's seats already cast.

    Roles from the preset are registered on the room (topics/prompt/
    priority from the seat spec); seats with count > 1 seat numbered
    copies ("Hero", "Hero 2", ...). display_overrides maps role ->
    display name for the first seat of that role.
    """
    overrides = dict(display_overrides or {})
    room = CastRoom(name=room_name or preset.label)
    for seat in preset.seats:
        room.register_role(
            seat.role, label=seat.display_name,
            default_topics=seat.topics, system_prompt=seat.system_prompt,
            priority_weight=seat.priority_weight)
    for seat in preset.seats:
        for i in range(seat.count):
            if i == 0 and seat.role in overrides:
                name = overrides[seat.role]
            elif i == 0:
                name = seat.display_name
            else:
                name = f"{seat.display_name} {i + 1}"
            room.add_persona(
                name, role=seat.role,
                metadata={"preset": preset.preset_id, "room_guidance": preset.room_guidance})
    return room


def save_preset(preset: RoomPreset, path) -> Path:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(preset.to_dict(), indent=2) + "\n", encoding="utf-8")
    return target


def load_preset(path) -> RoomPreset:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    return RoomPreset.from_dict(data)


__all__ = [
    "RoomPresetError", "SeatSpec", "RoomPreset",
    "ROLEPLAY", "STORY", "ENGINEERING", "BUILTIN_PRESETS",
    "list_presets", "get_preset", "instantiate_preset",
    "save_preset", "load_preset", "TOKEN",
]
