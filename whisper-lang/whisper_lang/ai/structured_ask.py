"""Typed structured AI `ask "..." -> Type` with auto-JSON validation & retry (WHISP-342)."""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

_FENCE_RE = re.compile(r"```(?:json)?\s*([\s\S]*?)```", re.IGNORECASE)


class StructuredAskError(ValueError):
    """Raised when structured AI output fails JSON parsing or type validation."""


@dataclass
class StructuredSchema:
    """Target Whisper type schema for `ask "..." -> Type`."""

    name: str
    fields: Dict[str, type]
    required: Optional[Sequence[str]] = None

    def required_fields(self) -> Tuple[str, ...]:
        if self.required is not None:
            return tuple(self.required)
        return tuple(self.fields.keys())

    def to_prompt_hint(self) -> str:
        spec = {k: v.__name__ for k, v in self.fields.items()}
        return f"Return ONLY valid JSON matching {self.name}: {json.dumps(spec)}"

    def validate(self, data: Any) -> Dict[str, Any]:
        if not isinstance(data, dict):
            raise StructuredAskError(f"Expected JSON object for {self.name}, got {type(data).__name__}")
        for req in self.required_fields():
            if req not in data:
                raise StructuredAskError(f"Missing required field '{req}' for {self.name}")
        for key, expected_ty in self.fields.items():
            if key not in data:
                continue
            val = data[key]
            if expected_ty is float and isinstance(val, int) and not isinstance(val, bool):
                data[key] = float(val)
                continue
            if expected_ty is int and isinstance(val, bool):
                raise StructuredAskError(f"Field '{key}' expected int, got bool")
            if not isinstance(val, expected_ty):
                raise StructuredAskError(
                    f"Field '{key}' expected {expected_ty.__name__}, got {type(val).__name__}"
                )
        return data


@dataclass
class StructuredResult:
    value: Dict[str, Any]
    attempts: int
    raw_response: str


def extract_json_payload(raw: str) -> Any:
    """Parse JSON from raw text or a ```json ... ``` markdown fence."""
    text = raw.strip()
    m = _FENCE_RE.search(text)
    if m:
        text = m.group(1).strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError as exc:
        raise StructuredAskError(f"Invalid JSON: {exc}") from exc


def structured_ask(
    prompt: str,
    schema: StructuredSchema,
    provider_fn: Callable[[str], str],
    max_retries: int = 2,
) -> StructuredResult:
    """Execute `ask "..." -> Type` with automatic JSON validation and retry."""
    last_err: Optional[Exception] = None
    current_prompt = f"{prompt}\n\n{schema.to_prompt_hint()}"

    for attempt in range(1, max(1, int(max_retries) + 1) + 1):
        raw = provider_fn(current_prompt)
        try:
            parsed = extract_json_payload(raw)
            validated = schema.validate(parsed)
            return StructuredResult(value=validated, attempts=attempt, raw_response=raw)
        except StructuredAskError as exc:
            last_err = exc
            current_prompt = (
                f"{prompt}\n\nPrevious output failed validation: {exc}.\n"
                f"{schema.to_prompt_hint()}"
            )

    raise StructuredAskError(
        f"Failed after {max_retries + 1} attempts for {schema.name}: {last_err}"
    )


def main() -> int:
    schema = StructuredSchema(name="TaskItem", fields={"title": str, "priority": int})
    responses = iter(
        [
            '{"title": "Fix bug", "priority": "high"}',  # invalid type -> triggers retry
            '```json\n{"title": "Fix bug", "priority": 1}\n```',  # valid on retry
        ]
    )
    res = structured_ask("Extract task", schema, lambda _p: next(responses), max_retries=2)
    assert res.attempts == 2
    assert res.value == {"title": "Fix bug", "priority": 1}
    print("WHISP-342 STRUCTURED ASK PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
