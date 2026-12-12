"""Recurring failure pattern detector (APEX-122).

Each failure is reduced to a signature: the exception class plus a message
with numbers, paths, and hex ids removed. A signature becomes a pattern
only after it shows up on at least ``min_count`` distinct tasks.
"""
from __future__ import annotations

import re
import sys
from collections import defaultdict
from typing import Optional, Sequence

_EXC = re.compile(r"([A-Za-z_][A-Za-z0-9_]*(?:Error|Exception))")
_NUM = re.compile(r"\b\d+\b")
_HEX = re.compile(r"\b0x[0-9a-fA-F]+\b")
_PATH = re.compile(r"(?:[A-Za-z]:\\[^\s:]+)|(?:/[\w./-]+)")
_WS = re.compile(r"\s+")


class PatternError(ValueError):
    pass


def signature(message: str) -> str:
    if not isinstance(message, str) or not message.strip():
        raise PatternError("failure message is empty")
    match = None
    for match in _EXC.finditer(message):
        pass
    kind = match.group(1) if match else "UNKNOWN"
    tail = message
    if match:
        tail = message[match.end():]
    tail = _HEX.sub("#", tail)
    tail = _PATH.sub("<path>", tail)
    tail = _NUM.sub("#", tail)
    tail = _WS.sub(" ", tail).strip(" :")
    return f"{kind}:{tail}" if tail else kind


def detect(events: Sequence[dict], *, min_count: int = 3) -> list[dict]:
    if min_count < 2:
        raise PatternError("min_count must be >= 2")
    grouped: dict[str, list[str]] = defaultdict(list)
    examples: dict[str, str] = {}
    for event in events:
        task_id = str(event.get("task_id") or "").strip()
        message = event.get("message")
        if not task_id:
            raise PatternError("task_id is required")
        sig = signature(str(message or ""))
        if task_id not in grouped[sig]:
            grouped[sig].append(task_id)
        examples.setdefault(sig, str(message))
    patterns = []
    for sig, tasks in grouped.items():
        if len(tasks) < min_count:
            continue
        patterns.append({
            "signature": sig,
            "count": len(tasks),
            "task_ids": list(tasks),
            "example": examples[sig],
        })
    patterns.sort(key=lambda row: (-row["count"], row["signature"]))
    return patterns


def _self_test() -> None:
    events = [
        {"task_id": "a", "message": "ModuleNotFoundError: No module named 'numpy'"},
        {"task_id": "b", "message": "ModuleNotFoundError: No module named 'numpy'"},
        {"task_id": "c", "message": "File \"C:\\\\proj\\\\app.py\", line 12\nModuleNotFoundError: No module named 'numpy'"},
        {"task_id": "d", "message": "SyntaxError: expected ':'"},
        {"task_id": "a", "message": "ModuleNotFoundError: No module named 'numpy'"},
    ]
    found = detect(events)
    assert len(found) == 1
    assert found[0]["count"] == 3
    assert found[0]["task_ids"] == ["a", "b", "c"]
    assert found[0]["signature"].startswith("ModuleNotFoundError:")
    assert detect(events, min_count=4) == []
    try:
        signature("   ")
        raise AssertionError("blank message must fail")
    except PatternError:
        pass
    print("APEX_122_OK")


def main(argv: Optional[Sequence[str]] = None) -> int:
    if argv is None and len(sys.argv) == 1:
        _self_test()
        return 0
    raise SystemExit("failure_patterns.py runs its self-test with no arguments")


if __name__ == "__main__":
    raise SystemExit(main())
