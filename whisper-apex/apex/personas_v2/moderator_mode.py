"""Persona conflict detection & tie-breaker moderator mode for Whisper APEX v2.0 Studio.

In a multi-persona studio, personas often back different options. This module
turns their proposals into a transparent moderation record:

  1. ``extract_stance``  - pulls an option from structured proposals or short text
  2. ``detect_conflict`` - groups proposals by normalised option and reports
                           whether the cast disagrees (weighted support)
  3. ``moderate``        - resolves consensus / majority / tie with deterministic
                           rules (confidence, call-order priority, designated
                           tie-breaker persona, or escalation to the user)

Every decision carries a full tally and human-readable rationale so the Web UI
and the audit log can show *why* an option won.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence


class ModeratorError(Exception):
    """Raised for invalid proposals or moderator configuration."""


@dataclass(frozen=True)
class Proposal:
    persona_id: str
    option: str
    confidence: float = 0.5
    rationale: str = ""

    @property
    def weight(self) -> float:
        return max(0.0, min(1.0, float(self.confidence)))


@dataclass
class OptionTally:
    option: str
    weight: float = 0.0
    votes: List[str] = field(default_factory=list)

    @property
    def supporters(self) -> int:
        return len(self.votes)

    def as_dict(self) -> Dict[str, Any]:
        return {
            "option": self.option,
            "weight": round(self.weight, 4),
            "votes": list(self.votes),
            "supporters": self.supporters,
        }


@dataclass
class ModerationDecision:
    status: str  # "unanimous" | "majority" | "tie_broken" | "escalated"
    winner: Optional[str]
    tally: List[OptionTally]
    rationale: str
    conflict: bool
    tie: bool = False
    tie_breaker: Optional[str] = None

    def as_dict(self) -> Dict[str, Any]:
        return {
            "status": self.status,
            "winner": self.winner,
            "conflict": self.conflict,
            "tie": self.tie,
            "tie_breaker": self.tie_breaker,
            "rationale": self.rationale,
            "tally": [t.as_dict() for t in self.tally],
        }


import re

_OPTION_PATTERNS = (
    r"\boption\s+([A-Za-z0-9_-]+)",
)
_STANCE_PREFIXES = (
    "i choose ",
    "i prefer ",
    "i support ",
    "let's go with ",
    "we should use ",
    "choose ",
    "prefer ",
    "support ",
)
_TRAILING_CONNECTORS = (" for ", " because ", " since ", " over ", " as ", " to ", " is ", " too", " also", " as well", " please")


def extract_stance(text: str) -> Optional[str]:
    """Extract a short option label from a persona's free-text reply.

    Looks for explicit vote phrases such as "I prefer Postgres" or "option B".
    Returns ``None`` when no clear stance can be found.
    """
    if not isinstance(text, str):
        return None
    lowered = text.lower()
    for pattern in _OPTION_PATTERNS:
        m = re.search(pattern, lowered)
        if m:
            return text[m.start(1):m.end(1)]
    for prefix in _STANCE_PREFIXES:
        idx = lowered.find(prefix)
        if idx == -1:
            continue
        rest = text[idx + len(prefix):].strip()
        # Stop at sentence punctuation or the first newline.
        for sep in ("\n", ".", ",", ";", "!", "?"):
            if sep in rest:
                rest = rest.split(sep, 1)[0]
        low_rest = rest.lower()
        cut = len(rest)
        for conn in _TRAILING_CONNECTORS:
            pos = low_rest.find(conn)
            if pos != -1:
                cut = min(cut, pos)
        candidate = rest[:cut].strip().strip("`'\"()[]{}*_").strip()
        if candidate and len(candidate) <= 60:
            return candidate
    return None


def _normalise_option(option: str) -> str:
    return " ".join(str(option).strip().split())


def _coerce_proposal(raw: Any) -> Proposal:
    if isinstance(raw, Proposal):
        p = raw
    elif isinstance(raw, Mapping):
        pid = raw.get("persona_id")
        option = raw.get("option")
        if option is None:
            option = raw.get("stance") if raw.get("stance") is not None else extract_stance(str(raw.get("content", "")))
        if not pid:
            raise ModeratorError("proposal requires persona_id")
        if not option:
            raise ModeratorError(f"proposal from {pid!r} has no option/stance")
        conf = raw.get("confidence", 0.5)
        try:
            conf = float(conf)
        except (TypeError, ValueError) as exc:
            raise ModeratorError("confidence must be a number") from exc
        p = Proposal(str(pid), _normalise_option(option), conf, str(raw.get("rationale", "")))
    else:
        raise ModeratorError("proposal must be a Proposal or mapping")
    if not p.persona_id:
        raise ModeratorError("persona_id must not be empty")
    if not p.option or not p.option.strip():
        raise ModeratorError("option must not be empty")
    if not (0.0 <= float(p.confidence) <= 1.0):
        raise ModeratorError("confidence must be within [0, 1]")
    return p


def build_tally(proposals: Iterable[Any]) -> List[OptionTally]:
    """Aggregate proposals by case-insensitive normalised option, sorted by weight."""
    buckets: Dict[str, OptionTally] = {}
    for raw in proposals:
        p = _coerce_proposal(raw)
        key = p.option.casefold()
        bucket = buckets.get(key)
        if bucket is None:
            bucket = OptionTally(option=p.option)
            buckets[key] = bucket
        bucket.weight += p.weight
        bucket.votes.append(p.persona_id)
    return sorted(buckets.values(), key=lambda t: (-t.weight, -t.supporters, t.option.casefold()))


def detect_conflict(proposals: Iterable[Any]) -> bool:
    """Return True when the cast backs more than one distinct option."""
    options = {_coerce_proposal(p).option.casefold() for p in proposals}
    return len(options) > 1


def moderate(
    proposals: Iterable[Any],
    *,
    tie_breakers: Optional[Sequence[str]] = None,
    tie_breaker_persona: Optional[str] = None,
    priority: Optional[Sequence[str]] = None,
    default_tie_breaker: str = "first",
) -> ModerationDecision:
    """Resolve persona proposals into a single decision.

    Resolution order:
      1. Only one distinct option     -> ``unanimous``
      2. Strict highest weight        -> ``majority``
      3. Exact weight tie:
         a. designated ``tie_breaker_persona``'s vote wins if present
         b. persona listed in ``tie_breakers`` speaks for that option, in order
         c. option priority list
         d. ``default_tie_breaker``: "first" (earliest proposal) or "escalate"
    """
    items = [_coerce_proposal(raw) for raw in proposals]
    if not items:
        raise ModeratorError("at least one proposal is required")

    tally = build_tally(items)
    conflict = len(tally) > 1
    if not conflict:
        only = tally[0]
        return ModerationDecision(
            status="unanimous",
            winner=only.option,
            tally=tally,
            rationale=f"All {len(items)} persona(s) support '{only.option}'.",
            conflict=False,
        )

    top = tally[0]
    runner_up = tally[1]
    if top.weight > runner_up.weight + 1e-9:
        return ModerationDecision(
            status="majority",
            winner=top.option,
            tally=tally,
            rationale=(
                f"'{top.option}' leads with weight {top.weight:.2f} "
                f"({top.supporters} supporter(s)) vs '{runner_up.option}' at {runner_up.weight:.2f}."
            ),
            conflict=True,
        )

    tied = [t for t in tally if abs(t.weight - top.weight) <= 1e-9]
    tied_options = {t.option.casefold() for t in tied}
    rationale_bits = [
        "Tie at weight %.2f between %s." % (top.weight, ", ".join(f"'{t.option}'" for t in tied))
    ]

    # 3a. Designated tie-breaker persona's own vote
    if tie_breaker_persona:
        for p in items:
            if p.persona_id == tie_breaker_persona and p.option.casefold() in tied_options:
                winner = next(t.option for t in tied if t.option.casefold() == p.option.casefold())
                rationale_bits.append(f"Designated tie-breaker {tie_breaker_persona} voted '{winner}'.")
                return ModerationDecision(
                    status="tie_broken", winner=winner, tally=tally, rationale=" ".join(rationale_bits),
                    conflict=True, tie=True, tie_breaker=f"persona:{tie_breaker_persona}",
                )

    # 3b. Ordered tie-breaker persona list
    for breaker in (tie_breakers or ()):
        for p in items:
            if p.persona_id == breaker and p.option.casefold() in tied_options:
                winner = next(t.option for t in tied if t.option.casefold() == p.option.casefold())
                rationale_bits.append(f"Tie-breaker {breaker} cast the deciding vote for '{winner}'.")
                return ModerationDecision(
                    status="tie_broken", winner=winner, tally=tally, rationale=" ".join(rationale_bits),
                    conflict=True, tie=True, tie_breaker=f"persona:{breaker}",
                )

    # 3c. Option priority order
    if priority:
        for pref in priority:
            key = _normalise_option(pref).casefold()
            match = next((t for t in tied if t.option.casefold() == key), None)
            if match:
                rationale_bits.append(f"Option priority order selected '{match.option}'.")
                return ModerationDecision(
                    status="tie_broken", winner=match.option, tally=tally, rationale=" ".join(rationale_bits),
                    conflict=True, tie=True, tie_breaker="priority",
                )

    # 3d. Fallback: earliest proposal or escalate
    if default_tie_breaker == "first":
        first = items[0]
        winner = next(t.option for t in tied if t.option.casefold() == first.option.casefold())
        rationale_bits.append(f"Earliest proposal ({first.persona_id}) selected '{winner}' by default.")
        return ModerationDecision(
            status="tie_broken", winner=winner, tally=tally, rationale=" ".join(rationale_bits),
            conflict=True, tie=True, tie_breaker="first_proposal",
        )
    if default_tie_breaker == "escalate":
        rationale_bits.append("No tie-breaker configured; escalating to the user.")
        return ModerationDecision(
            status="escalated", winner=None, tally=tally, rationale=" ".join(rationale_bits),
            conflict=True, tie=True, tie_breaker=None,
        )
    raise ModeratorError("default_tie_breaker must be 'first' or 'escalate'")


def main() -> int:
    # 1. Free-text stance extraction
    assert extract_stance("I prefer Postgres for its RLS support.") == "Postgres"
    assert extract_stance("Let's go with Redis.") == "Redis"
    assert extract_stance("Option B is cheaper") == "B"
    assert extract_stance("No strong opinion here") is None

    # 2. Unanimous
    d = moderate([
        Proposal("arch", "Postgres", 0.9),
        Proposal("sec", "postgres", 0.8),
    ])
    assert d.status == "unanimous" and d.winner == "Postgres" and not d.conflict
    assert d.tally[0].supporters == 2

    # 3. Clear majority by confidence weight
    d = moderate([
        {"persona_id": "arch", "option": "Postgres", "confidence": 0.9},
        {"persona_id": "sec", "option": "Postgres", "confidence": 0.7},
        {"persona_id": "ux", "option": "Mongo", "confidence": 0.4},
    ])
    assert d.status == "majority" and d.winner == "Postgres"
    assert d.conflict and not d.tie and d.tie_breaker is None

    # 4. Tie broken by designated persona
    tied = [
        {"persona_id": "arch", "option": "Postgres", "confidence": 0.8},
        {"persona_id": "sec", "option": "SQLite", "confidence": 0.8},
    ]
    d = moderate(tied, tie_breaker_persona="sec")
    assert d.status == "tie_broken" and d.winner == "SQLite"
    assert d.tie and d.tie_breaker == "persona:sec"

    # 5. Tie broken by ordered tie_breakers list
    d = moderate(tied, tie_breakers=["ux", "arch"])
    assert d.status == "tie_broken" and d.winner == "Postgres"
    assert d.tie_breaker == "persona:arch"

    # 6. Priority order, then default escalation
    d = moderate(tied, priority=["sqlite", "postgres"])
    assert d.winner == "SQLite" and d.tie_breaker == "priority"
    d = moderate(tied, default_tie_breaker="escalate")
    assert d.status == "escalated" and d.winner is None

    # 7. Validation
    try:
        moderate([])
        raise AssertionError("expected empty proposals error")
    except ModeratorError:
        pass
    for bad in (
        lambda: moderate([{"persona_id": "a"}]),
        lambda: moderate([{"persona_id": "a", "option": "x", "confidence": 2}]),
        lambda: moderate([{"persona_id": "a", "option": " "}]),
        lambda: moderate([{"option": "x"}]),
        lambda: moderate("not a list item"),
    ):
        try:
            bad()
            raise AssertionError("expected ModeratorError")
        except ModeratorError:
            pass

    print("APEX2_019_OK: moderator conflict detection and tie-breakers verified")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
