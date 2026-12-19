"""Per-persona token budget & context-window trimmer (APEX2-009, Pillar 1).

Companion to APEX2-008's model router: routing picks the brain,
this module decides what fits in it. Responsibilities:

* **Token estimation** — a deterministic chars/4 estimator with
  tokenizer-agnostic guards (never claims exact counts).
* **Context trimming** — given a persona's system prompt (pinned),
  recent turn messages (highest value), and optional long-term
  memories, fit everything into the routed model's context window
  minus a reserved completion budget (or the persona's per-turn
  token cap, whichever is tighter). Trimming drops oldest history
  first, then lowest-importance memories, then truncates the oldest
  remaining message with an explicit elision marker — it never
  silently returns an over-budget prompt.
* **Budget enforcement** — a ``PersonaBudget`` caps a persona's
  spend per turn and per day (sliding window over an injectable
  clock); ``charge()`` records actual usage and raises before a
  call that would breach either cap.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Callable, Iterable, Mapping, Optional, Sequence

from apex.personas_v2.persona_models import MODEL_REGISTRY, PersonaModelPolicy

TOKEN = "APEX2-009_OK"

ELISION = "\n[...trimmed for context window...]\n"


class PersonaBudgetError(ValueError):
    pass


def estimate_tokens(text: str) -> int:
    """Deterministic rough token estimate: ~4 chars/token, min 1."""
    if not isinstance(text, str):
        raise PersonaBudgetError(f"text must be str, got {type(text).__name__}")
    if not text:
        return 0
    return max(1, (len(text) + 3) // 4)


@dataclass(frozen=True)
class TrimmedPrompt:
    persona_id: str
    model_id: str
    system_prompt: str
    messages: tuple          # formatted history lines that survived
    memories_used: tuple     # memory texts included
    estimated_tokens: int
    budget_tokens: int
    dropped_messages: int
    dropped_memories: int
    truncated: bool

    def prompt_text(self) -> str:
        parts = [self.system_prompt] if self.system_prompt else []
        parts.extend(self.messages)
        return "\n".join(parts)

    def to_dict(self) -> dict:
        return {"persona_id": self.persona_id, "model_id": self.model_id,
                "messages": list(self.messages), "memories_used": list(self.memories_used),
                "estimated_tokens": self.estimated_tokens,
                "budget_tokens": self.budget_tokens,
                "dropped_messages": self.dropped_messages,
                "dropped_memories": self.dropped_memories,
                "truncated": self.truncated}


def _format_contribution(item) -> str:
    """Format a crosstalk history item (Contribution or CrosstalkMessage)."""
    speaker = getattr(item, "speaker", None) or getattr(item, "persona_id", None) or "?"
    text = getattr(item, "text", None) or getattr(item, "content", None) or str(item)
    return f"{speaker}: {text}"


class ContextTrimmer:
    """Fits system + history + memories into a token budget."""

    def __init__(self, *, reserve_completion_tokens: int = 512):
        if reserve_completion_tokens < 0:
            raise PersonaBudgetError("reserve_completion_tokens must be >= 0")
        self.reserve_completion_tokens = int(reserve_completion_tokens)

    def effective_budget(self, policy: PersonaModelPolicy, model_id: str,
                         *, completion_reserve: int | None = None) -> int:
        spec = MODEL_REGISTRY.get(model_id)
        if spec is None:
            raise PersonaBudgetError(f"unknown model {model_id!r}")
        reserve = (self.reserve_completion_tokens if completion_reserve is None
                   else int(completion_reserve))
        budget = spec.context_length - reserve
        if policy.max_tokens_per_turn is not None:
            budget = min(budget, policy.max_tokens_per_turn)
        if budget <= 0:
            raise PersonaBudgetError(
                f"effective budget <= 0 for {model_id} "
                f"(context {spec.context_length}, reserve {reserve})")
        return budget

    def trim(self, persona_id: str, policy: PersonaModelPolicy, model_id: str,
             *, system_prompt: str,
             history: Sequence[Contribution | str] = (),
             memories: Sequence[str] = (),
             completion_reserve: int | None = None) -> TrimmedPrompt:
        budget = self.effective_budget(policy, model_id,
                                       completion_reserve=completion_reserve)
        system_cost = estimate_tokens(system_prompt)
        if system_cost > budget:
            raise PersonaBudgetError(
                f"system prompt alone ({system_cost} tok) exceeds budget "
                f"({budget} tok) for {persona_id!r}")

        lines: list[str] = []
        for item in history:
            lines.append(str(item) if isinstance(item, str)
                         else _format_contribution(item))
        mem_texts = [str(m) for m in memories]

        # Value order: memories are reference material (first to go are
        # the LAST/lowest in call order = least important), history is
        # conversational context (drop oldest first, keep the tail).
        kept_memories = list(mem_texts)
        kept_lines = list(lines)
        dropped_memories = 0
        dropped_messages = 0

        def total() -> int:
            return (system_cost
                    + sum(estimate_tokens(x) for x in kept_lines)
                    + sum(estimate_tokens(m) for m in kept_memories))

        while kept_memories and total() > budget:
            kept_memories.pop()          # lowest-importance memory last-in
            dropped_memories += 1
        # Drop oldest history, but always keep at least the newest line
        # (truncated if needed) — dropping everything would lose the
        # most recent conversational context entirely.
        while len(kept_lines) > 1 and total() > budget:
            kept_lines.pop(0)            # oldest conversational turn first
            dropped_messages += 1

        truncated = False
        if total() > budget and kept_lines:
            # Last resort: keep the newest line, truncated with marker,
            # sized to exactly fit the remaining budget.
            newest = kept_lines[-1]
            head = newest.split(": ", 1)[0] + ": " if ": " in newest else ""
            room = budget - system_cost - estimate_tokens(head) - estimate_tokens(ELISION)
            if room <= 0:
                kept_lines = []
                dropped_messages += 1
            else:
                body = newest[len(head):]
                cut = body[: max(0, room * 4)]
                kept_lines = [head + cut + ELISION.strip()]
                truncated = True
        if total() > budget:
            # Even system+marker cannot fit: fail loudly rather than
            # silently returning an over-budget prompt.
            raise PersonaBudgetError(
                f"cannot fit context for {persona_id!r} into {budget} tokens "
                f"(system alone {system_cost})")

        final_lines = ([f"[memory] {m}" for m in kept_memories] + kept_lines)
        return TrimmedPrompt(
            persona_id=persona_id, model_id=model_id,
            system_prompt=str(system_prompt), messages=tuple(final_lines),
            memories_used=tuple(kept_memories),
            estimated_tokens=total(), budget_tokens=budget,
            dropped_messages=dropped_messages,
            dropped_memories=dropped_memories, truncated=truncated)


@dataclass
class PersonaBudget:
    """Sliding-window spend caps (per turn and per day) per persona."""
    per_turn_tokens: int | None = None
    per_day_tokens: int | None = None
    window_seconds: float = 86400.0
    clock: Callable[[], float] = field(default_factory=time.time)
    _charges: list = field(default_factory=list)  # (persona_id, tokens, at)

    def __post_init__(self):
        for name in ("per_turn_tokens", "per_day_tokens"):
            value = getattr(self, name)
            if value is not None and value <= 0:
                raise PersonaBudgetError(f"{name} must be > 0 or None, got {value}")

    def _in_window(self, persona_id: str, now: float) -> int:
        cutoff = now - self.window_seconds
        return sum(t for pid, t, at in self._charges
                   if pid == persona_id and at >= cutoff)

    def remaining(self, persona_id: str) -> dict:
        now = self.clock()
        spent = self._in_window(persona_id, now)
        return {
            "spent_in_window": spent,
            "per_day_remaining": (None if self.per_day_tokens is None
                                  else max(0, self.per_day_tokens - spent)),
            "per_turn_cap": self.per_turn_tokens,
        }

    def check(self, persona_id: str, tokens: int) -> None:
        if tokens < 0:
            raise PersonaBudgetError("tokens must be >= 0")
        if self.per_turn_tokens is not None and tokens > self.per_turn_tokens:
            raise PersonaBudgetError(
                f"{persona_id!r} turn of {tokens} tok exceeds per-turn cap "
                f"{self.per_turn_tokens}")
        if self.per_day_tokens is not None:
            spent = self._in_window(persona_id, self.clock())
            if spent + tokens > self.per_day_tokens:
                raise PersonaBudgetError(
                    f"{persona_id!r} would exceed daily budget "
                    f"({spent}+{tokens} > {self.per_day_tokens})")

    def charge(self, persona_id: str, tokens: int) -> None:
        """check() + record actual spend."""
        self.check(persona_id, tokens)
        self._charges.append((persona_id, int(tokens), self.clock()))


def assemble_prompt(trimmer: ContextTrimmer, budget: PersonaBudget,
                    policy: PersonaModelPolicy, model_id: str, *,
                    system_prompt: str,
                    history: Sequence = (),
                    memories: Sequence[str] = ()) -> TrimmedPrompt:
    """Trim to window, then charge the estimate against the budget."""
    prompt = trimmer.trim(policy.persona_id, policy, model_id,
                          system_prompt=system_prompt, history=history,
                          memories=memories)
    budget.charge(policy.persona_id, prompt.estimated_tokens)
    return prompt


__all__ = [
    "PersonaBudgetError", "estimate_tokens", "ContextTrimmer",
    "TrimmedPrompt", "PersonaBudget", "assemble_prompt", "ELISION", "TOKEN",
]
