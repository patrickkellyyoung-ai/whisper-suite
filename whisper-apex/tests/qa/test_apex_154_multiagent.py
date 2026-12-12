"""QA integration test for APEX-154: Planner + builder + verifier isolation."""

import os
import subprocess
import sys
import tempfile

sys.path.insert(0, r"C:\Users\Kelly\Desktop\Projects\whisper_apex")

from apex.coding.multifile_edit import FileEdit, apply_multifile_edits
from apex.planning.decomposer import decompose_goal


def test_planner_builder_verifier_isolation() -> None:
    # 1. Planner stage (pure planning, no workspace writes)
    plan = decompose_goal("Implement greeter module and verify output")
    assert len(plan) == 2
    assert all(t.acceptance_criteria for t in plan)

    with tempfile.TemporaryDirectory() as ws:
        mod_path = os.path.join(ws, "greeter.py")

        # 2. Builder stage (isolated workspace write)
        apply_multifile_edits([
            FileEdit(mod_path, "def hello():\n    return 'APEX'\n"),
        ])
        assert os.path.isfile(mod_path)

        # 3. Verifier stage (independent subprocess check)
        res = subprocess.run(
            [sys.executable, "-B", "-c", f"import sys; sys.path.insert(0, r'{ws}'); import greeter; assert greeter.hello() == 'APEX'"],
            capture_output=True,
            text=True,
        )
        assert res.returncode == 0, res.stderr


if __name__ == "__main__":
    test_planner_builder_verifier_isolation()
    print("APEX-154 PASS: planner + builder + verifier isolation verified")