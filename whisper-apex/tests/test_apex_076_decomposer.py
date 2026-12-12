"""Tests for APEX-076 (apex/planning/decomposer.py)."""

import sys

sys.path.insert(0, r"C:\Users\Kelly\Desktop\Projects\whisper_apex")

from apex.planning.decomposer import decompose_goal


def test_decompose_goal_structured_tasks() -> None:
    tasks = decompose_goal("Create SQLite schema and implement REST endpoints then run integration tests")
    assert len(tasks) == 3
    assert tasks[0].depends_on == []
    assert tasks[1].depends_on == ["task-01"]
    assert tasks[2].depends_on == ["task-02"]
    for t in tasks:
        assert t.title
        assert len(t.acceptance_criteria) >= 1
        assert all(c.strip() for c in t.acceptance_criteria)

    try:
        decompose_goal("   ")
        raise AssertionError("Expected ValueError for empty goal")
    except ValueError:
        pass


if __name__ == "__main__":
    test_decompose_goal_structured_tasks()
    print("APEX-076 PASS: decomposer.py produced structured tasks with non-empty acceptance criteria")