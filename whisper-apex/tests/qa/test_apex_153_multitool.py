"""QA integration test for APEX-153: multi-tool read/edit/terminal/test workflow."""

import os
import subprocess
import sys
import tempfile

sys.path.insert(0, r"C:\Users\Kelly\Desktop\Projects\whisper_apex")

from apex.coding.multifile_edit import FileEdit, apply_multifile_edits
from apex.tools.fs_dir import create_dir, list_dir


def test_multitool_read_edit_terminal_test_workflow() -> None:
    with tempfile.TemporaryDirectory() as ws:
        pkg_dir = create_dir(os.path.join(ws, "pkg"), [ws])
        mod_path = os.path.join(pkg_dir, "math_ops.py")
        test_path = os.path.join(pkg_dir, "test_math_ops.py")

        # 1. Initial write + read
        with open(mod_path, "w", encoding="utf-8") as f:
            f.write("def mul(a, b):\n    return a + b\n")
        assert "a + b" in open(mod_path, encoding="utf-8").read()

        # 2. Atomic multi-file edit (fix bug + add test)
        apply_multifile_edits([
            FileEdit(mod_path, "def mul(a, b):\n    return a * b\n"),
            FileEdit(test_path, "from math_ops import mul\nassert mul(3, 4) == 12\nprint('OK')\n"),
        ])
        assert sorted(list_dir(pkg_dir, [ws])) == ["math_ops.py", "test_math_ops.py"]

        # 3. Terminal execution of test
        res = subprocess.run(
            [sys.executable, "-B", test_path],
            cwd=pkg_dir,
            capture_output=True,
            text=True,
        )
        assert res.returncode == 0, res.stderr
        assert "OK" in res.stdout


if __name__ == "__main__":
    test_multitool_read_edit_terminal_test_workflow()
    print("APEX-153 PASS: multi-tool read/edit/terminal/test workflow verified")