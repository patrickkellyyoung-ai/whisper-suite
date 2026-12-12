"""Tests for APEX-079 (apex/planning/reviser.py)."""

import sys

sys.path.insert(0, r"C:\Users\Kelly\Desktop\Projects\whisper_apex")

from apex.planning.reviser import PlanStep, PlanVersion, revise_plan


def test_revise_plan_preserves_completed_and_versions() -> None:
    v1 = PlanVersion(
        version=1,
        steps=[
            PlanStep("s1", "Inspect repo", status="completed"),
            PlanStep("s2", "Edit config.yaml", status="pending"),
            PlanStep("s3", "Run deploy", status="pending"),
        ],
        reason="initial",
    )
    v2 = revise_plan(
        v1,
        [
            PlanStep("s2b", "Migrate config.toml", status="pending"),
            PlanStep("s3", "Run deploy", status="pending"),
        ],
        reason="discovered config uses TOML instead of YAML",
    )
    assert v2.version == 2
    assert v2.steps[0] == PlanStep("s1", "Inspect repo", status="completed")
    assert [s.id for s in v2.steps] == ["s1", "s2b", "s3"]
    assert "TOML" in v2.reason


if __name__ == "__main__":
    test_revise_plan_preserves_completed_and_versions()
    print("APEX-079 PASS: reviser.py preserved completed tasks and versioned revised plan")