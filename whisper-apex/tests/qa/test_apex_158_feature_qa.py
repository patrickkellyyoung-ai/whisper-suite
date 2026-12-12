"""QA integration test for APEX-158: Bounded feature implementation."""

import os
import subprocess
import sys
import tempfile

sys.path.insert(0, r"C:\Users\Kelly\Desktop\Projects\whisper_apex")

from apex.coding.multifile_edit import FileEdit, apply_multifile_edits
from apex.planning.decomposer import decompose_goal


def test_bounded_feature_implementation_qa() -> None:
    tasks = decompose_goal("Implement slugify helper and verify edge cases")
    assert len(tasks) == 2

    with tempfile.TemporaryDirectory() as ws:
        mod_path = os.path.join(ws, "slug.py")
        test_path = os.path.join(ws, "test_slug.py")

        apply_multifile_edits([
            FileEdit(
                mod_path,
                "import re\ndef slugify(text: str) -> str:\n    return re.sub(r'[^a-z0-9]+', '-', text.lower()).strip('-')\n",
            ),
            FileEdit(
                test_path,
                "from slug import slugify\nassert slugify('Hello, World!') == 'hello-world'\nassert slugify('  APEX 2.0  ') == 'apex-2-0'\n",
            ),
        ])

        res = subprocess.run(
            [sys.executable, "-B", test_path],
            cwd=ws,
            capture_output=True,
            text=True,
        )
        assert res.returncode == 0, res.stderr


if __name__ == "__main__":
    test_bounded_feature_implementation_qa()
    print("APEX-158 PASS: bounded feature implementation QA verified")