"""Task-preserving conversation summarization for Whisper APEX."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence


_FILE_REF_RE = re.compile(r"(?:[A-Za-z]:\\|/)?[\w./\\-]+\.(?:py|rs|ts|tsx|js|json|md|toml|yaml|yml)\b")
_DECISION_RE = re.compile(r"\b(?:decided|agreed|must|will use|chosen|selected|resolved)\b", re.IGNORECASE)


@dataclass(frozen=True)
class ConversationMessage:
    role: str
    content: str
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class TaskSummary:
    goal: str
    decisions: List[str]
    open_questions: List[str]
    file_refs: List[str]
    recent_turns: List[ConversationMessage]
    dropped_turn_count: int
    summary_text: str


class TaskPreservingSummarizer:
    """Compacts long conversations while preserving task goals, decisions, and file refs."""

    def __init__(self, keep_recent: int = 4, max_summary_chars: int = 2000) -> None:
        if keep_recent < 0:
            raise ValueError("keep_recent must be >= 0")
        self.keep_recent = keep_recent
        self.max_summary_chars = max_summary_chars

    def summarize(
        self,
        messages: Sequence[ConversationMessage],
        explicit_goal: Optional[str] = None,
    ) -> TaskSummary:
        if not messages:
            return TaskSummary(
                goal=explicit_goal or "",
                decisions=[],
                open_questions=[],
                file_refs=[],
                recent_turns=[],
                dropped_turn_count=0,
                summary_text=f"Goal: {explicit_goal}" if explicit_goal else "",
            )

        split_idx = max(0, len(messages) - self.keep_recent) if self.keep_recent > 0 else len(messages)
        older = list(messages[:split_idx])
        recent = list(messages[split_idx:])

        goal = explicit_goal or ""
        if not goal:
            for msg in messages:
                if msg.role == "user" and msg.content.strip():
                    goal = msg.content.strip().splitlines()[0][:240]
                    break

        decisions: List[str] = []
        open_questions: List[str] = []
        file_refs: List[str] = []
        seen_refs = set()

        for msg in older:
            for ref in _FILE_REF_RE.findall(msg.content):
                if ref not in seen_refs:
                    seen_refs.add(ref)
                    file_refs.append(ref)

            for line in msg.content.splitlines():
                s = line.strip()
                if not s:
                    continue
                if s.endswith("?") and s not in open_questions:
                    open_questions.append(s[:200])
                elif _DECISION_RE.search(s) and s not in decisions:
                    decisions.append(s[:200])

        lines: List[str] = []
        if goal:
            lines.append(f"Goal: {goal}")
        if decisions:
            lines.append("Decisions: " + " | ".join(decisions[:5]))
        if file_refs:
            lines.append("Files: " + ", ".join(file_refs[:10]))
        if open_questions:
            lines.append("Open questions: " + " | ".join(open_questions[:3]))

        summary_text = "\n".join(lines)[: self.max_summary_chars]
        return TaskSummary(
            goal=goal,
            decisions=decisions,
            open_questions=open_questions,
            file_refs=file_refs,
            recent_turns=recent,
            dropped_turn_count=len(older),
            summary_text=summary_text,
        )
