"""APEX-122: only failures that repeat across tasks become patterns."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from apex.eval.failure_patterns import PatternError, detect, signature


def test_same_import_error_on_three_tasks_is_one_pattern():
    events = [
        {"task_id": "t1", "message": 'File "C:\\repo\\a.py", line 4\nModuleNotFoundError: No module named \'numpy\''},
        {"task_id": "t2", "message": "ModuleNotFoundError: No module named 'numpy'"},
        {"task_id": "t3", "message": "ModuleNotFoundError: No module named 'numpy'"},
        {"task_id": "t4", "message": "SyntaxError: invalid syntax"},
    ]
    assert signature(events[0]["message"]) == signature(events[1]["message"])
    found = detect(events, min_count=3)
    assert len(found) == 1
    assert found[0]["count"] == 3
    assert found[0]["task_ids"] == ["t1", "t2", "t3"]
    assert "numpy" in found[0]["signature"]
    assert "SyntaxError" not in found[0]["signature"]


def test_repeats_inside_one_task_do_not_count_and_blanks_fail():
    events = [
        {"task_id": "only", "message": "TimeoutError: timed out after 30 seconds"},
        {"task_id": "only", "message": "TimeoutError: timed out after 5 seconds"},
        {"task_id": "other", "message": "TimeoutError: timed out after 9 seconds"},
    ]
    assert detect(events, min_count=2)[0]["count"] == 2
    assert detect(events, min_count=3) == []
    try:
        detect([{"task_id": "", "message": "RuntimeError: boom"}])
        raise AssertionError("blank task id must fail")
    except PatternError as exc:
        assert "task_id" in str(exc)
    try:
        signature("")
        raise AssertionError("blank message must fail")
    except PatternError as exc:
        assert "empty" in str(exc)
