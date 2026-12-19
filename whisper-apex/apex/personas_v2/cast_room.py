"""Unlimited cast room manager for Whisper APEX v2.0 Studio.

A cast room holds any number of personas (Coder, Reviewer, QA, Researcher, or
custom roles) that share a conversation while keeping isolated memories. This
module is the management layer: register roles, add/remove/update personas at
any time without resetting existing cast state, keep a stable turn order, and
serialize the whole room to/from JSON.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import json
import re
import time
from typing import Any, Dict, Iterable, List, Optional, Sequence

try:
    from .speaker_selector import PersonaProfile
except ImportError:  # direct script execution (python cast_room.py)
    from speaker_selector import PersonaProfile

SCHEMA_VERSION = 1
TOKEN = "APEX2-005_OK"


class CastRoomError(ValueError):
    """Raised for invalid cast-room operations."""


@dataclass(frozen=True)
class RoleTemplate:
    role: str
    label: str
    default_topics: Sequence[str] = field(default_factory=tuple)
    system_prompt: str = ""
    priority_weight: float = 1.0


DEFAULT_ROLES: Dict[str, RoleTemplate] = {
    "coder": RoleTemplate(
        role="coder",
        label="Coder",
        default_topics=("code", "implementation", "bug", "refactor", "api"),
        system_prompt="You are the Coder. Write and revise working code, explain trade-offs concisely.",
        priority_weight=1.1,
    ),
    "reviewer": RoleTemplate(
        role="reviewer",
        label="Reviewer",
        default_topics=("review", "architecture", "design", "correctness", "performance"),
        system_prompt="You are the Reviewer. Audit code for correctness, clarity, and edge cases.",
        priority_weight=1.2,
    ),
    "qa": RoleTemplate(
        role="qa",
        label="QA",
        default_topics=("test", "testing", "coverage", "regression", "qa"),
        system_prompt="You are QA. Design tests, probe edge cases, and report reproducible failures.",
        priority_weight=1.15,
    ),
    "researcher": RoleTemplate(
        role="researcher",
        label="Researcher",
        default_topics=("research", "docs", "comparison", "options", "evidence"),
        system_prompt="You are the Researcher. Gather context, cite sources, and summarize findings.",
        priority_weight=1.0,
    ),
    "custom": RoleTemplate(
        role="custom",
        label="Custom",
        default_topics=(),
        system_prompt="You are a custom cast member. Follow the room instructions.",
        priority_weight=1.0,
    ),
}


@dataclass
class CastPersona:
    """A single cast member seated in a room."""

    persona_id: str
    display_name: str
    role: str = "custom"
    topics: Sequence[str] = field(default_factory=tuple)
    priority_weight: float = 1.0
    system_prompt: str = ""
    model: Optional[str] = None
    metadata: Dict[str, Any] = field(default_factory=dict)
    joined_at: float = field(default_factory=time.time)

    def as_selector_profile(self) -> PersonaProfile:
        return PersonaProfile(
            persona_id=self.persona_id,
            display_name=self.display_name,
            topics=tuple(self.topics),
            priority_weight=float(self.priority_weight),
        )

    def to_dict(self) -> Dict[str, Any]:
        return {
            "persona_id": self.persona_id,
            "display_name": self.display_name,
            "role": self.role,
            "topics": list(self.topics),
            "priority_weight": float(self.priority_weight),
            "system_prompt": self.system_prompt,
            "model": self.model,
            "metadata": dict(self.metadata),
            "joined_at": float(self.joined_at),
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "CastPersona":
        if not isinstance(data, dict):
            raise CastRoomError("persona entry must be an object")
        persona_id = str(data.get("persona_id", "")).strip()
        display_name = str(data.get("display_name", "")).strip()
        if not persona_id or not display_name:
            raise CastRoomError("persona entry requires persona_id and display_name")
        return cls(
            persona_id=persona_id,
            display_name=display_name,
            role=str(data.get("role", "custom")),
            topics=tuple(data.get("topics", ()) or ()),
            priority_weight=float(data.get("priority_weight", 1.0)),
            system_prompt=str(data.get("system_prompt", "")),
            model=data.get("model"),
            metadata=dict(data.get("metadata", {}) or {}),
            joined_at=float(data.get("joined_at", time.time())),
        )


def _slugify(name: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "_", name.strip().lower()).strip("_")
    return slug or "persona"


class CastRoom:
    """Manages an unbounded cast of personas for one studio room."""

    def __init__(
        self,
        name: str = "Untitled Room",
        room_id: Optional[str] = None,
        max_cast: Optional[int] = None,
    ) -> None:
        if max_cast is not None and int(max_cast) < 1:
            raise CastRoomError("max_cast must be >= 1 or None for unlimited")
        self.room_id = room_id or f"room_{int(time.time() * 1000)}"
        self.name = str(name)
        self.max_cast = int(max_cast) if max_cast is not None else None
        self._roles: Dict[str, RoleTemplate] = dict(DEFAULT_ROLES)
        self._cast: Dict[str, CastPersona] = {}
        self._turn_order: List[str] = []
        self._history: List[Dict[str, Any]] = []

    # ---- role templates -------------------------------------------------
    def register_role(
        self,
        role: str,
        label: Optional[str] = None,
        default_topics: Sequence[str] = (),
        system_prompt: str = "",
        priority_weight: float = 1.0,
    ) -> RoleTemplate:
        if not str(role or "").strip():
            raise CastRoomError("role name must be non-empty")
        clean = _slugify(role)
        template = RoleTemplate(
            role=clean,
            label=str(label or role),
            default_topics=tuple(t.strip().lower() for t in default_topics if str(t).strip()),
            system_prompt=str(system_prompt),
            priority_weight=float(priority_weight),
        )
        self._roles[clean] = template
        return template

    def list_roles(self) -> List[Dict[str, Any]]:
        return [
            {
                "role": t.role,
                "label": t.label,
                "default_topics": list(t.default_topics),
                "priority_weight": t.priority_weight,
                "builtin": t.role in DEFAULT_ROLES and t == DEFAULT_ROLES[t.role],
            }
            for t in self._roles.values()
        ]

    # ---- cast management ------------------------------------------------
    def add_persona(
        self,
        display_name: str,
        role: str = "custom",
        persona_id: Optional[str] = None,
        topics: Optional[Sequence[str]] = None,
        priority_weight: Optional[float] = None,
        system_prompt: Optional[str] = None,
        model: Optional[str] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> CastPersona:
        name = str(display_name or "").strip()
        if not name:
            raise CastRoomError("display_name must be non-empty")
        role_key = _slugify(role or "custom")
        template = self._roles.get(role_key)
        if template is None:
            raise CastRoomError(f"unknown role {role!r}; register it first")
        if self.max_cast is not None and len(self._cast) >= self.max_cast:
            raise CastRoomError(f"cast is full (max_cast={self.max_cast})")

        if persona_id is not None and not str(persona_id).strip():
            raise CastRoomError("persona_id must not be blank")
        base_id = _slugify(persona_id) if persona_id is not None else _slugify(name)
        pid = base_id
        suffix = 2
        while pid in self._cast:
            if persona_id is not None:
                raise CastRoomError(f"persona_id {persona_id!r} already seated")
            pid = f"{base_id}_{suffix}"
            suffix += 1

        resolved_topics = tuple(
            t.strip().lower()
            for t in (template.default_topics if topics is None else topics)
            if str(t).strip()
        )
        member = CastPersona(
            persona_id=pid,
            display_name=name,
            role=template.role,
            topics=resolved_topics,
            priority_weight=float(
                template.priority_weight if priority_weight is None else priority_weight
            ),
            system_prompt=str(template.system_prompt if system_prompt is None else system_prompt),
            model=model,
            metadata=dict(metadata or {}),
        )
        self._cast[pid] = member
        self._turn_order.append(pid)
        self._log("add", pid, {"role": member.role})
        return member

    def remove_persona(self, persona_id: str) -> CastPersona:
        member = self._require(persona_id)
        del self._cast[persona_id]
        self._turn_order = [p for p in self._turn_order if p != persona_id]
        self._log("remove", persona_id, {})
        return member

    def update_persona(self, persona_id: str, **changes: Any) -> CastPersona:
        member = self._require(persona_id)
        allowed = {
            "display_name",
            "topics",
            "priority_weight",
            "system_prompt",
            "model",
            "metadata",
        }
        unknown = set(changes) - allowed
        if unknown:
            raise CastRoomError(f"unsupported persona fields: {sorted(unknown)}")
        if "display_name" in changes:
            new_name = str(changes["display_name"] or "").strip()
            if not new_name:
                raise CastRoomError("display_name must be non-empty")
            member.display_name = new_name
        if "topics" in changes and changes["topics"] is not None:
            member.topics = tuple(
                t.strip().lower() for t in changes["topics"] if str(t).strip()
            )
        if "priority_weight" in changes and changes["priority_weight"] is not None:
            weight = float(changes["priority_weight"])
            if weight <= 0:
                raise CastRoomError("priority_weight must be > 0")
            member.priority_weight = weight
        if "system_prompt" in changes and changes["system_prompt"] is not None:
            member.system_prompt = str(changes["system_prompt"])
        if "model" in changes:
            member.model = changes["model"]
        if "metadata" in changes and changes["metadata"] is not None:
            member.metadata = dict(changes["metadata"])
        self._log("update", persona_id, {k: True for k in changes})
        return member

    def set_role(self, persona_id: str, role: str) -> CastPersona:
        member = self._require(persona_id)
        role_key = _slugify(role)
        template = self._roles.get(role_key)
        if template is None:
            raise CastRoomError(f"unknown role {role!r}; register it first")
        member.role = template.role
        if not member.topics:
            member.topics = tuple(template.default_topics)
        if not member.system_prompt:
            member.system_prompt = template.system_prompt
        self._log("set_role", persona_id, {"role": member.role})
        return member

    # ---- queries --------------------------------------------------------
    def _require(self, persona_id: str) -> CastPersona:
        pid = str(persona_id or "").strip()
        if pid not in self._cast:
            raise CastRoomError(f"persona {persona_id!r} is not in room {self.room_id}")
        return self._cast[pid]

    def get_persona(self, persona_id: str) -> CastPersona:
        return self._require(persona_id)

    def has_persona(self, persona_id: str) -> bool:
        return str(persona_id or "").strip() in self._cast

    def list_personas(self, role: Optional[str] = None) -> List[CastPersona]:
        members = list(self._cast.values())
        if role is not None:
            role_key = _slugify(role)
            members = [m for m in members if m.role == role_key]
        return members

    def by_role(self) -> Dict[str, List[str]]:
        grouped: Dict[str, List[str]] = {}
        for member in self._cast.values():
            grouped.setdefault(member.role, []).append(member.persona_id)
        return grouped

    def selector_profiles(self) -> List[PersonaProfile]:
        return [m.as_selector_profile() for m in self._cast.values()]

    def count(self) -> int:
        return len(self._cast)

    def is_full(self) -> bool:
        return self.max_cast is not None and len(self._cast) >= self.max_cast

    def memory_namespace(self, persona_id: str) -> str:
        member = self._require(persona_id)
        return f"persona:{self.room_id}:{member.persona_id}"

    # ---- turn order -----------------------------------------------------
    @property
    def turn_order(self) -> List[str]:
        return list(self._turn_order)

    def set_turn_order(self, persona_ids: Iterable[str]) -> List[str]:
        ids = [str(p).strip() for p in persona_ids]
        if not ids:
            raise CastRoomError("turn order must not be empty")
        if len(set(ids)) != len(ids):
            raise CastRoomError("turn order contains duplicates")
        for pid in ids:
            self._require(pid)
        missing = [pid for pid in self._cast if pid not in ids]
        self._turn_order = ids + missing
        self._log("turn_order", None, {"order": list(self._turn_order)})
        return list(self._turn_order)

    def next_speaker(self, after_persona_id: Optional[str] = None) -> Optional[str]:
        if not self._turn_order:
            return None
        if after_persona_id is None:
            return self._turn_order[0]
        current = str(after_persona_id).strip()
        if current not in self._turn_order:
            return self._turn_order[0]
        idx = self._turn_order.index(current)
        return self._turn_order[(idx + 1) % len(self._turn_order)]

    # ---- persistence ----------------------------------------------------
    def to_dict(self) -> Dict[str, Any]:
        return {
            "schema_version": SCHEMA_VERSION,
            "room_id": self.room_id,
            "name": self.name,
            "max_cast": self.max_cast,
            "roles": [
                {
                    "role": t.role,
                    "label": t.label,
                    "default_topics": list(t.default_topics),
                    "system_prompt": t.system_prompt,
                    "priority_weight": t.priority_weight,
                }
                for t in self._roles.values()
            ],
            "cast": [m.to_dict() for m in self._cast.values()],
            "turn_order": list(self._turn_order),
            "history": list(self._history),
        }

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), indent=2)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "CastRoom":
        if not isinstance(data, dict):
            raise CastRoomError("room payload must be an object")
        room = cls(
            name=data.get("name", "Untitled Room"),
            room_id=data.get("room_id"),
            max_cast=data.get("max_cast"),
        )
        for role_entry in data.get("roles", []) or []:
            if not isinstance(role_entry, dict) or not role_entry.get("role"):
                continue
            role_name = str(role_entry["role"])
            if role_name in DEFAULT_ROLES and role_name not in (
                r.get("role") for r in data.get("roles", [])
            ):
                continue
            room._roles[role_name] = RoleTemplate(
                role=role_name,
                label=str(role_entry.get("label", role_name)),
                default_topics=tuple(role_entry.get("default_topics", ()) or ()),
                system_prompt=str(role_entry.get("system_prompt", "")),
                priority_weight=float(role_entry.get("priority_weight", 1.0)),
            )
        for entry in data.get("cast", []) or []:
            member = CastPersona.from_dict(entry)
            if member.persona_id in room._cast:
                raise CastRoomError(f"duplicate persona_id in payload: {member.persona_id}")
            room._cast[member.persona_id] = member
            room._turn_order.append(member.persona_id)
        stored_order = [str(p) for p in data.get("turn_order", []) or []]
        if stored_order:
            valid = [p for p in stored_order if p in room._cast]
            valid += [p for p in room._cast if p not in valid]
            room._turn_order = valid
        room._history = list(data.get("history", []) or [])
        return room

    @classmethod
    def from_json(cls, text: str) -> "CastRoom":
        try:
            payload = json.loads(text)
        except (TypeError, ValueError) as exc:
            raise CastRoomError(f"invalid room JSON: {exc}") from exc
        return cls.from_dict(payload)

    # ---- history --------------------------------------------------------
    def _log(self, action: str, persona_id: Optional[str], detail: Dict[str, Any]) -> None:
        self._history.append(
            {
                "ts": time.time(),
                "action": action,
                "persona_id": persona_id,
                "detail": detail,
            }
        )

    def history(self) -> List[Dict[str, Any]]:
        return list(self._history)


def main() -> int:
    room = CastRoom(name="Engineering Roundtable")
    assert room.max_cast is None  # unlimited by default

    # Built-in roles
    coder = room.add_persona("Ada", role="coder", model="qwen-9b")
    reviewer = room.add_persona("Rex", role="reviewer")
    qa = room.add_persona("Tess", role="qa")
    researcher = room.add_persona("Nova", role="researcher")
    assert coder.persona_id == "ada" and coder.topics
    assert reviewer.system_prompt.startswith("You are the Reviewer")
    assert room.count() == 4

    # Custom role + mid-conversation additions without resetting cast
    room.register_role(
        "security",
        label="Security Auditor",
        default_topics=("auth", "encryption"),
        system_prompt="You are the Security Auditor.",
        priority_weight=1.3,
    )
    sec = room.add_persona("Mira", role="security")
    assert sec.role == "security" and sec.priority_weight == 1.3

    # Duplicate display names get unique ids
    dup = room.add_persona("Ada", role="coder")
    assert dup.persona_id == "ada_2"
    assert room.get_persona("ada").display_name == "Ada"

    # Role update + removal + turn rotation
    room.set_role("ada_2", "qa")
    assert room.get_persona("ada_2").role == "qa"
    removed = room.remove_persona("nova")
    assert removed.persona_id == "nova" and not room.has_persona("nova")
    first = room.next_speaker()
    assert first is not None
    assert room.next_speaker(first) != first

    # Selective listener: only coder/reviewer personas for speaker selection
    profiles = room.selector_profiles()
    assert {p.persona_id for p in profiles} == {"ada", "rex", "tess", "mira", "ada_2"}

    # Isolation namespace
    assert room.memory_namespace("ada") != room.memory_namespace("rex")

    # JSON round trip
    clone = CastRoom.from_json(room.to_json())
    assert clone.name == room.name
    assert clone.count() == room.count()
    assert clone.turn_order == room.turn_order
    assert clone.get_persona("mira").topics == sec.topics

    # Error paths
    for bad in (
        lambda: room.add_persona("X", role="nonexistent"),
        lambda: room.add_persona("   "),
        lambda: room.remove_persona("ghost"),
        lambda: room.add_persona("Ada", persona_id="ada"),
    ):
        try:
            bad()
            raise AssertionError("expected CastRoomError")
        except CastRoomError:
            pass

    print(TOKEN)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
