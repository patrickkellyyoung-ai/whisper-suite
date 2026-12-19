"""WHISP-531 Whisper canvas bouncer runtime acceptance tests."""
from __future__ import annotations

import sys
import re
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from whisper_lang.vm.full_runtime import run_whisper_program


DEMO = ROOT / "examples" / "canvas_bouncer.wh"


def test_canvas_demo_executes_and_emits_interactive_game():
    source = DEMO.read_text(encoding="utf-8")
    assert len(source.splitlines()) == 27
    _ret, output, _env = run_whisper_program(source, source_path=DEMO, capture_stdout=True)
    html = "\n".join(output[1:])
    assert output[0] == "WHISP_531_CANVAS_BOUNCER_PASS"
    assert '<canvas id="game" width="640" height="360"' in html
    assert 'canvas.getContext("2d")' in html
    assert "requestAnimationFrame(frame)" in html
    assert 'addEventListener("keydown"' in html and 'addEventListener("keyup"' in html
    assert 'addEventListener("pointermove"' in html
    assert "score++" in html and "lives--" in html and "Game over" in html
    assert 'addEventListener("click"' in html
    node = shutil.which("node")
    if node:
        script = re.search(r"<script>\s*(.*?)\s*</script>", html, re.DOTALL)
        assert script is not None
        checked = subprocess.run(
            [node, "--check"], input=script.group(1), text=True,
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=15,
        )
        assert checked.returncode == 0, checked.stdout


def main() -> int:
    code = pytest.main(["-q", "-p", "no:cacheprovider", str(Path(__file__))])
    if code == 0:
        print("WHISP_531_CANVAS_BOUNCER_TESTS_PASS")
    return int(code)


if __name__ == "__main__":
    raise SystemExit(main())
