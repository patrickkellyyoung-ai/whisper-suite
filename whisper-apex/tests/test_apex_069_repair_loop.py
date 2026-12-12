"""Tests for APEX-069 (apex/coding/repair_loop.py)."""

import os
import subprocess
import sys
import tempfile

sys.path.insert(0, r"C:\Users\Kelly\Desktop\Projects\whisper_apex")

from apex.coding.repair_loop import run_repair_loop


def test_repair_loop_fixes_broken_fixture() -> None:
    with tempfile.TemporaryDirectory() as tmpdir:
        mod_path = os.path.join(tmpdir, "calc.py")
        with open(mod_path, "w", encoding="utf-8") as f:
            f.write("def add(a, b):\n    return a - b\n")

        def run_test() -> tuple[bool, str]:
            res = subprocess.run(
                [sys.executable, "-B", "-c", f"import sys; sys.path.insert(0, r'{tmpdir}'); import calc; assert calc.add(2, 3) == 5"],
                capture_output=True,
                text=True,
            )
            return res.returncode == 0, res.stderr or res.stdout

        candidates = [
            lambda src: src.replace("a - b", "a * b"),  # wrong fix
            lambda src: src.replace("a - b", "a + b"),  # right fix
        ]

        result = run_repair_loop(mod_path, run_test, candidates, max_retries=3)
        assert result.fixed is True
        assert len(result.attempts) == 2
        assert result.attempts[0].passed is False
        assert result.attempts[1].passed is True
        assert "+    return a + b" in result.attempts[1].diff


if __name__ == "__main__":
    test_repair_loop_fixes_broken_fixture()
    print("APEX-069 PASS: repair_loop.py fixed broken fixture within retry budget")