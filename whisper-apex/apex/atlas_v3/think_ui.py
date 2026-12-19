"""Split model output into ordered text spans for the reasoning disclosure UI."""
from __future__ import annotations

import re
from pathlib import Path
from typing import TypedDict

_TAG = re.compile(r"</?think>", re.IGNORECASE)


class ReasoningSpan(TypedDict):
    reasoning: bool
    text: str


def reasoning_spans(output: str) -> list[ReasoningSpan]:
    spans: list[ReasoningSpan] = []
    start = depth = 0

    def append(text: str, reasoning: bool) -> None:
        if not text:
            return
        if spans and spans[-1]["reasoning"] == reasoning:
            spans[-1]["text"] += text
        else:
            spans.append({"reasoning": reasoning, "text": text})

    for tag in _TAG.finditer(output):
        closing = tag[0][1] == "/"
        if closing and not depth:
            continue
        append(output[start:tag.start()], reasoning=depth > 0)
        depth += -1 if closing else 1
        start = tag.end()
    append(output[start:], reasoning=depth > 0)
    return spans


def main() -> int:
    import pytest

    tests = Path(__file__).with_name("test_apex2_078_think_ui.py")
    result = pytest.main([str(tests), "-q", "-p", "no:cacheprovider"])
    if result == pytest.ExitCode.OK:
        print("APEX2-078-R2 REASONING UI PASSED")
    return int(result)


if __name__ == "__main__":
    raise SystemExit(main())
