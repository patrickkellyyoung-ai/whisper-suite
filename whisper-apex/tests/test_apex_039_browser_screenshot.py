"""Tests for APEX-039 (apex/tools/browser_screenshot.py)."""

import os
import sys
import tempfile

sys.path.insert(0, r"C:\Users\Kelly\Desktop\Projects\whisper_apex")

from apex.tools.browser_screenshot import capture_screenshot


def test_browser_screenshot_valid_png() -> None:
    with tempfile.TemporaryDirectory() as tmpdir:
        art = capture_screenshot("task-001", "step-03", tmpdir)
        assert os.path.isfile(art.path)
        assert art.bytes > 0
        assert art.task_id == "task-001"
        assert art.step_id == "step-03"
        with open(art.path, "rb") as f:
            raw = f.read()
        assert raw.startswith(b"\x89PNG\r\n\x1a\n"), "Output must be a valid PNG"
        assert raw.endswith(b"IEND\xaeB`\x82"), "Output must end with valid PNG IEND"


if __name__ == "__main__":
    test_browser_screenshot_valid_png()
    print("APEX-039 PASS: browser_screenshot.py produced valid non-empty PNG artifact")