"""Smart multi-persona speaker selector (explicit, topic, freshness) for Whisper APEX v2.0 Studio."""

from __future__ import annotations

from dataclasses import dataclass, field
import re
from typing import Any, Dict, Iterable, List, Sequence


@dataclass(frozen=True)
class PersonaProfile:
    persona_id: str
    display_name: str
    topics: Sequence[str] = field(default_factory=tuple)
    priority_weight: float = 1.0


class SpeakerSelector:
    """Selects the next speaker(s) in a multi-persona studio session."""

    def __init__(
        self,
        explicit_bonus: float = 10.0,
        topic_weight: float = 2.0,
        freshness_weight: float = 1.5,
    ) -> None:
        self.explicit_bonus = float(explicit_bonus)
        self.topic_weight = float(topic_weight)
        self.freshness_weight = float(freshness_weight)

    @staticmethod
    def _tokenize(text: str) -> set[str]:
        return set(re.findall(r"[a-z0-9_]+", text.lower()))

    def _is_explicitly_addressed(self, message: str, persona: PersonaProfile) -> bool:
        msg_lower = message.lower()
        if f"@{persona.persona_id.lower()}" in msg_lower:
            return True
        name_pattern = rf"\b{re.escape(persona.display_name.lower())}\b"
        return bool(re.search(name_pattern, msg_lower))

    def _topic_score(self, msg_tokens: set[str], persona: PersonaProfile) -> float:
        if not persona.topics or not msg_tokens:
            return 0.0
        topic_tokens = {t.lower() for t in persona.topics}
        overlap = len(msg_tokens & topic_tokens)
        return float(overlap) * self.topic_weight

    def _freshness_score(self, persona_id: str, recent_speakers: Sequence[str]) -> float:
        if not recent_speakers:
            return self.freshness_weight
        # More recent speakers get lower freshness; non-recent get full freshness_weight
        for idx, spk in enumerate(reversed(recent_speakers)):
            if spk == persona_id:
                # idx=0 means spoke last turn -> 0.0; idx=1 -> 0.5 * weight, etc.
                ratio = min(1.0, idx / max(1, len(recent_speakers)))
                return round(self.freshness_weight * ratio, 4)
        return self.freshness_weight

    def select_speakers(
        self,
        message: str,
        personas: Iterable[PersonaProfile],
        recent_speakers: Sequence[str] = (),
        max_speakers: int = 1,
    ) -> List[Dict[str, Any]]:
        persona_list = list(personas)
        if not persona_list:
            raise ValueError("personas must not be empty")
        if max_speakers < 1:
            raise ValueError("max_speakers must be >= 1")

        msg_tokens = self._tokenize(message)
        scored: List[Dict[str, Any]] = []

        for p in persona_list:
            explicit = self._is_explicitly_addressed(message, p)
            topic = self._topic_score(msg_tokens, p)
            freshness = self._freshness_score(p.persona_id, recent_speakers)
            total = ((self.explicit_bonus if explicit else 0.0) + topic + freshness) * p.priority_weight

            if explicit:
                reason = "explicit"
            elif topic > 0.0:
                reason = "topic"
            else:
                reason = "freshness"

            scored.append(
                {
                    "persona_id": p.persona_id,
                    "display_name": p.display_name,
                    "score": round(total, 4),
                    "reason": reason,
                    "explicit": explicit,
                    "topic_score": round(topic, 4),
                    "freshness_score": round(freshness, 4),
                }
            )

        scored.sort(key=lambda item: (-item["score"], item["persona_id"]))
        return scored[:max_speakers]


def main() -> int:
    personas = [
        PersonaProfile("arch", "Architect", topics=("architecture", "database", "sql", "schema")),
        PersonaProfile("sec", "Sentinel", topics=("security", "auth", "encryption", "audit")),
        PersonaProfile("ux", "Lyra", topics=("ui", "design", "accessibility", "layout")),
    ]
    selector = SpeakerSelector()

    # 1. Explicit mention overrides topic and freshness
    res_exp = selector.select_speakers(
        "@ux can you review the database schema?",
        personas,
        recent_speakers=["ux"],
    )
    assert res_exp[0]["persona_id"] == "ux"
    assert res_exp[0]["reason"] == "explicit"

    # 2. Topic match selects Security
    res_top = selector.select_speakers(
        "We need to audit our encryption and auth flow.",
        personas,
        recent_speakers=["arch"],
    )
    assert res_top[0]["persona_id"] == "sec"
    assert res_top[0]["reason"] == "topic"

    # 3. Freshness rotates away from recent speakers when no topic matches
    res_fresh = selector.select_speakers(
        "What should we do next?",
        personas,
        recent_speakers=["sec", "arch"],
    )
    assert res_fresh[0]["persona_id"] == "ux"
    assert res_fresh[0]["reason"] == "freshness"

    print("PASS: APEX2-003 speaker_selector verified")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
